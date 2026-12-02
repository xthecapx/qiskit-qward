"""Tests for qward.qaqs: frozen-model inference, footprint parity, Rigetti support and cost models.

The fixtures in ``tests/data/qaqs`` come from the thesis dataset: the original scikit-learn /
XGBoost / LightGBM predictions on stored feature rows for all 25 quality models and the IBM
HybridCostModel, plus 35 real validation circuits (IBM Fez, Kingston, unseen Marrakesh, and
Rigetti Cepheus-1-108Q) with their stored footprints, frozen-model predictions and billed cost.
"""

import base64
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeKingston

from qward.qaqs import (
    Device,
    Target,
    _inference,
    available_models,
    braket_devices,
    calculate_braket_cost,
    model_card,
    predict,
    predict_cost,
)
from qward.qaqs.footprint import (
    as_row,
    compile_portable_circuit,
    compiled_footprint,
    ensure_barrier,
    logical_footprint,
    quantum_specific,
)
from qward.qaqs.models import DATA_DIR, load_model

DATA = Path(__file__).resolve().parent / "data" / "qaqs"
GOLDEN = json.loads((DATA / "golden_models.json").read_text(encoding="utf-8"))["models"]
FIXTURES = json.loads((DATA / "validation_fixtures.json").read_text(encoding="utf-8"))["fixtures"]

QUALITY_MODELS = [m for m in GOLDEN if not m.startswith("cost")]


def _circuit(blob: str) -> QuantumCircuit:
    return qpy.load(io.BytesIO(base64.b64decode(blob)))[0]


def _matrix(rows):
    return np.array([[np.nan if v is None else v for v in row] for row in rows], dtype=float)


class TestInferenceParity(unittest.TestCase):
    """NumPy inference must reproduce all original sklearn / XGBoost / LightGBM predictions."""

    def test_every_quality_model_matches_the_original(self):
        self.assertEqual(len(QUALITY_MODELS), 25)
        for model_id in QUALITY_MODELS:
            with self.subTest(model=model_id):
                gold = GOLDEN[model_id]
                model = load_model(model_id)
                self.assertEqual(model["features"], gold["features"])
                got = _inference.predict_quality(model, _matrix(gold["rows"]))
                np.testing.assert_allclose(got, gold["raw"], atol=1e-5, rtol=0)

    def test_cost_model_matches_the_original_across_chips_and_shots(self):
        gold = GOLDEN["cost/billed_seconds"]
        model = load_model("cost/billed_seconds")
        matrix = _matrix(gold["rows"])
        columns = {name: matrix[:, i] for i, name in enumerate(gold["features"])}

        # 1,024 shots (per-chip physical + GBR residual)
        got = _inference.predict_cost(model, columns, chips=gold["chips"])
        np.testing.assert_allclose(got["billed_seconds"], gold["raw"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(got["physical"], gold["physical"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            got["circuit_seconds"], gold["circuitSeconds"], atol=1e-9, rtol=0
        )
        self.assertTrue(np.all(got["residual_applied"]))
        self.assertFalse(np.any(got["unseen_chip"]))

        # 4,096 shots (physical scaling only; residual gated off)
        cols_4096 = {**columns, "shots": np.full(len(matrix), 4096.0)}
        got_4096 = _inference.predict_cost(model, cols_4096, chips=gold["chips"])
        np.testing.assert_allclose(got_4096["billed_seconds"], gold["raw4096"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(got_4096["physical"], gold["physical4096"], atol=1e-9, rtol=0)
        self.assertFalse(np.any(got_4096["residual_applied"]))
        np.testing.assert_array_equal(got_4096["residual"], np.zeros(len(matrix)))

        # Unseen IBM chip uses fallback per-shot offset and flags unseen_chip=True
        unseen_mat = _matrix(gold["unseenRows"])
        unseen_cols = {name: unseen_mat[:, i] for i, name in enumerate(gold["features"])}
        got_unseen = _inference.predict_cost(
            model, unseen_cols, chips=["ibm_unseen_test"] * len(unseen_mat)
        )
        np.testing.assert_allclose(
            got_unseen["billed_seconds"], gold["unseenRaw"], atol=1e-9, rtol=0
        )
        self.assertTrue(np.all(got_unseen["unseen_chip"]))

    def test_missing_values_use_training_medians(self):
        model = load_model("ibm_kingston/success")
        row = np.full((1, len(model["features"])), np.nan)
        imputer = model["estimator"]["steps"][0]
        filled = np.array([imputer["medians"]])
        np.testing.assert_allclose(
            _inference.predict_quality(model, row), _inference.predict_quality(model, filled)
        )


class TestFootprintParity(unittest.TestCase):
    """The footprint code reproduces stored values for IBM and Rigetti validation circuits."""

    def test_footprint_matches_stored_training_columns(self):
        providers_seen = set()
        for fixture in FIXTURES:
            providers_seen.add(fixture["provider"])
            with self.subTest(
                provider=fixture["provider"], chip=fixture["chip"], config=fixture["config"]
            ):
                mine = {
                    **logical_footprint(_circuit(fixture["logicalQpy"])),
                    **compiled_footprint(_circuit(fixture["isaQpy"])),
                }
                for column, stored in fixture["storedFeatures"].items():
                    if stored is None or column.startswith("a.quantum_specific"):
                        continue
                    self.assertIn(column, mine)
                    self.assertAlmostEqual(float(mine[column]), float(stored), places=9, msg=column)
        self.assertEqual(providers_seen, {"ibm", "rigetti"})

    def test_rigetti_portable_compilation_matches_submitted_circuit(self):
        rigetti_fixtures = [f for f in FIXTURES if f["provider"] == "rigetti"]
        self.assertGreater(len(rigetti_fixtures), 0)
        for fixture in rigetti_fixtures:
            with self.subTest(config=fixture["config"]):
                logical = _circuit(fixture["logicalQpy"])
                compiled = compile_portable_circuit(logical)
                mine = {**logical_footprint(logical), **compiled_footprint(compiled)}
                for column, stored in fixture["storedFeatures"].items():
                    if stored is None or column.startswith("a.quantum_specific"):
                        continue
                    self.assertAlmostEqual(float(mine[column]), float(stored), places=9, msg=column)

    def test_quantum_specific_metrics_match_training_values(self):
        try:
            import torch  # pylint: disable=import-outside-toplevel,unused-import
        except ImportError:
            self.skipTest("PyTorch is not installed")
        checked = 0
        for fixture in FIXTURES:
            circuit = _circuit(fixture["logicalQpy"])
            stored = {
                k: v
                for k, v in fixture["storedFeatures"].items()
                if k.startswith("a.quantum_specific") and v is not None
            }
            if circuit.num_qubits > 4 or not stored:
                continue
            with self.subTest(config=fixture["config"]):
                mine = quantum_specific(circuit)
                self.assertEqual(mine["a.quantum_specific_present"], 1.0)
                for column, value in stored.items():
                    # QuantumSpecificMetrics runs in float32 (PyTorch complex64).
                    self.assertAlmostEqual(mine[column], value, delta=max(1e-5, 1e-5 * abs(value)))
                checked += 1
        self.assertGreater(checked, 0)

    def test_quantum_specific_is_absent_for_wide_or_dynamic_circuits(self):
        wide = QuantumCircuit(9, 9)
        wide.h(range(9))
        wide.measure(range(9), range(9))
        self.assertEqual(quantum_specific(wide), {"a.quantum_specific_present": 0.0})


class TestPredictionsFromStoredFootprints(unittest.TestCase):
    """Footprint -> prediction equals the frozen model predictions, including Rigetti & cost."""

    def test_quality_equals_frozen_model_predictions(self):
        for fixture in FIXTURES:
            footprint = dict(fixture["storedFeatures"])
            footprint["a.quantum_specific_present"] = (
                1.0 if footprint.get("a.quantum_specific.magic") is not None else 0.0
            )
            for model_id, expected in fixture["expectedQuality"].items():
                with self.subTest(
                    chip=fixture["chip"], config=fixture["config"], model_id=model_id
                ):
                    model = load_model(model_id)
                    row = as_row(footprint, model["features"], target_chip=fixture["chip"])
                    value = _inference.predict_quality(model, row)[0]
                    lo, hi = model["clip"]
                    self.assertAlmostEqual(float(np.clip(value, lo, hi)), expected, places=5)

    def test_cost_equals_frozen_model_on_stored_inputs(self):
        checked = 0
        for fixture in FIXTURES:
            if fixture["expectedCostSeconds"] is None:
                continue
            footprint = compiled_footprint(_circuit(fixture["isaQpy"]))
            footprint["duration_s"] = fixture["storedDuration"]
            footprint["dynamic"] = fixture["dynamic"]
            result = predict_cost(
                footprint,
                chip=fixture["chip"],
                twirling=fixture["twirling"],
                dynamical_decoupling=fixture["dynamicalDecoupling"],
            )
            with self.subTest(chip=fixture["chip"], config=fixture["config"]):
                self.assertAlmostEqual(result.seconds, fixture["expectedCostSeconds"], places=6)
                self.assertTrue(result.residual_applied)
                self.assertFalse(result.unseen_chip)
                self.assertEqual(result.billed_seconds, int(np.ceil(result.seconds - 1e-9)))
                self.assertAlmostEqual(result.resource_units, result.seconds / 60.0, places=12)
                if fixture["expectedCostSeconds4096"] is not None:
                    r4096 = predict_cost(
                        footprint,
                        shots=4096,
                        chip=fixture["chip"],
                        twirling=fixture["twirling"],
                        dynamical_decoupling=fixture["dynamicalDecoupling"],
                    )
                    self.assertAlmostEqual(
                        r4096.seconds, fixture["expectedCostSeconds4096"], places=6
                    )
                    self.assertFalse(r4096.residual_applied)
                    self.assertEqual(r4096.residual_seconds, 0.0)
            checked += 1
        self.assertGreater(checked, 15)


class TestPredictApi(unittest.TestCase):
    """The public ``predict`` and cost APIs across IBM and Rigetti / AWS Braket."""

    @classmethod
    def setUpClass(cls):
        cls.circuit = QuantumCircuit(3, 3)
        cls.circuit.h(0)
        cls.circuit.cx(0, 1)
        cls.circuit.cx(1, 2)
        cls.circuit.measure(range(3), range(3))
        cls.result = predict(cls.circuit, FakeFez(), quantum_specific_metrics=False)

    def test_returns_footprint_quality_and_costs(self):
        r = self.result
        self.assertEqual(len(r.quality), 25)  # 5 scopes x 5 targets
        self.assertIn("b.two_qubit_gates", r.footprint)
        self.assertEqual(r.footprint["b.two_qubit_gates"], 2)
        for q in r.quality.values():
            self.assertTrue(0.0 <= q.value <= 1.0)
        self.assertIsNotNone(r.cost)
        self.assertEqual(r.cost.chip, "ibm_fez")
        self.assertFalse(r.cost.unseen_chip)
        self.assertTrue(r.cost.residual_applied)
        self.assertTrue(1.9 < r.cost.seconds < 2.1)
        self.assertEqual(r.cost.billed_seconds, 2)
        self.assertIsNotNone(r.braket_cost)
        self.assertEqual(r.braket_cost.device, "Cepheus-1-108Q")
        self.assertAlmostEqual(r.braket_cost.total_usd, 0.30 + 1024 * 0.000425, places=9)

    def test_each_prediction_carries_its_validation_score(self):
        success = self.result.quality["ibm_fez/success"]
        self.assertIsNotNone(success.validation_r2)
        self.assertGreater(success.validation_r2, 0.5)
        self.assertEqual(len(self.result.quality_table()), 25)
        rigetti = self.result.quality["Cepheus-1-108Q/hellinger"]
        self.assertIsNotNone(rigetti.validation_r2)
        self.assertGreater(rigetti.validation_r2, 0.7)

    def test_rigetti_only_prediction_works_without_ibm_or_aws_backend(self):
        r_default = predict(self.circuit, quantum_specific_metrics=False)
        r_named = predict(self.circuit, "Cepheus-1-108Q", quantum_specific_metrics=False)
        r_alias = predict(self.circuit, "rigetti", quantum_specific_metrics=False)
        self.assertEqual(len(r_default.quality), 10)  # Cepheus-1-108Q + pooled x 5 targets
        self.assertIsNone(r_default.cost)
        self.assertIsNotNone(r_default.braket_cost)
        self.assertEqual(r_default.braket_cost.device, "Cepheus-1-108Q")
        for key in r_default.quality:
            self.assertAlmostEqual(
                r_default.quality[key].value, r_named.quality[key].value, places=9
            )
            self.assertAlmostEqual(
                r_default.quality[key].value, r_alias.quality[key].value, places=9
            )

    def test_ionq_forte_uses_pooled_and_exact_braket_price(self):
        r = predict(self.circuit, "Forte-1", shots=100, quantum_specific_metrics=False)
        self.assertEqual(len(r.quality), 5)  # pooled x 5 targets
        self.assertTrue(any("exploratory" in w for w in r.quality["pooled/success"].warnings))
        self.assertIsNone(r.cost)
        self.assertIsNotNone(r.braket_cost)
        self.assertEqual(r.braket_cost.device, "Forte-1")
        self.assertAlmostEqual(r.braket_cost.total_usd, 0.30 + 100 * 0.08, places=9)

    def test_ibm_scope_without_ibm_backend_raises(self):
        with self.assertRaises(ValueError):
            predict(self.circuit, None, chips=("ibm_fez",))

    def test_dsr_is_flagged_as_unreliable(self):
        dsr = self.result.quality["ibm_kingston/dsr"]
        self.assertTrue(any("DSR" in w for w in dsr.warnings))
        self.assertFalse(dsr.reliable)

    def test_fake_backend_and_missing_quantum_specific_are_reported(self):
        self.assertTrue(any("fake backend" in w for w in self.result.warnings))
        fez_dsr = self.result.quality["ibm_fez/dsr"]
        self.assertTrue(any("quantum-specific" in w for w in fez_dsr.warnings))

    def test_cost_warns_outside_validated_shots_and_for_unseen_chips(self):
        base = predict_cost(self.result.footprint, shots=1024, chip="ibm_fez", price_per_ru=96.0)
        more = predict_cost(self.result.footprint, shots=4096, chip="ibm_fez")
        unseen = predict_cost(self.result.footprint, shots=1024, chip="ibm_torino")
        self.assertEqual(base.warnings, ())
        self.assertAlmostEqual(base.estimated_usd, base.resource_units * 96.0, places=9)
        self.assertFalse(more.residual_applied)
        self.assertEqual(more.residual_seconds, 0.0)
        self.assertTrue(any("not validated" in w for w in more.warnings))
        self.assertGreater(more.seconds, base.seconds)
        self.assertTrue(unseen.unseen_chip)
        self.assertTrue(any("fallback" in w for w in unseen.warnings))

    def test_braket_cost_calculator_exact_tariffs_and_validation(self):
        devs = braket_devices()
        self.assertIn("Cepheus-1-108Q", devs)
        self.assertIn("Forte-1", devs)
        rig = calculate_braket_cost("Cepheus-1-108Q", shots=1024, tasks=5)
        self.assertAlmostEqual(rig.per_task_usd, 0.30 + 1024 * 0.000425, places=9)
        self.assertAlmostEqual(rig.task_fee_total_usd, 1.50, places=9)
        self.assertAlmostEqual(rig.shot_fee_total_usd, 5 * 1024 * 0.000425, places=9)
        self.assertAlmostEqual(rig.total_usd, 5 * rig.per_task_usd, places=9)
        ionq = calculate_braket_cost("ionq", shots=100, tasks=2)
        self.assertEqual(ionq.device, "Forte-1")
        self.assertAlmostEqual(ionq.total_usd, 2 * (0.30 + 100 * 0.08), places=9)
        with self.assertRaisesRegex(ValueError, "IBM Quantum device"):
            calculate_braket_cost(Device.IBM_FEZ)
        with self.assertRaises(ValueError):
            calculate_braket_cost("unknown_qpu")
        with self.assertRaises(ValueError):
            calculate_braket_cost(Device.RIGETTI_CEPHEUS, shots=-1)
        with self.assertRaises(ValueError):
            calculate_braket_cost(Device.RIGETTI_CEPHEUS, tasks=0)

    def test_enums_result_get_dataframe_and_summary(self):
        r = self.result
        # StrEnum identity with raw strings
        self.assertEqual(Device.RIGETTI_CEPHEUS, "Cepheus-1-108Q")
        self.assertEqual(Target.SUCCESS_ADJ, "success_adj")

        # result.get(Device, Target) matches dict lookup and rejects missing keys cleanly
        self.assertEqual(
            r.get(Device.IBM_FEZ, Target.SUCCESS),
            r.quality["ibm_fez/success"],
        )
        self.assertEqual(
            r.get(Device.RIGETTI_CEPHEUS, Target.TVD),
            r.quality["Cepheus-1-108Q/tvd"],
        )
        self.assertEqual(
            r.get("pooled", "hellinger"),
            r.quality["pooled/hellinger"],
        )
        with self.assertRaises(KeyError):
            r.get(Device.IBM_MARRAKESH, Target.SUCCESS)

        # model_card accepts (Device, Target) directly
        self.assertEqual(
            model_card(Device.IBM_KINGSTON, Target.SUCCESS),
            model_card("ibm_kingston/success"),
        )

        # to_dataframe: compact default, device/target filtering, and full mode
        df = r.to_dataframe()
        self.assertEqual(len(df), 25)
        self.assertEqual(
            list(df.columns),
            ["chip", "target", "prediction", "validation_r2", "validation_mae", "verdict"],
        )
        df_rig = r.to_dataframe(device=Device.RIGETTI_CEPHEUS)
        self.assertEqual(len(df_rig), 5)
        self.assertEqual(set(df_rig["chip"]), {"Cepheus-1-108Q"})
        df_one = r.to_dataframe(device=Device.IBM_FEZ, target=Target.SUCCESS, full=True)
        self.assertEqual(len(df_one), 1)
        self.assertIn("warnings", df_one.columns)
        self.assertIn("model", df_one.columns)

        # format_summary / summary chaining
        text = r.format_summary()
        self.assertIn("QAQS summary", text)
        self.assertIn("ibm_fez", text)
        self.assertIn("Cepheus-1-108Q", text)
        self.assertIn("IBM cost", text)
        self.assertIn("AWS Braket cost", text)
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            chained = r.summary()
        finally:
            sys.stdout = old_stdout
        self.assertIs(chained, r)
        self.assertEqual(buf.getvalue().strip(), text)

        # End-to-end enum usage in predict / predict_cost / calculate_braket_cost
        rig = predict(self.circuit, Device.RIGETTI_CEPHEUS, quantum_specific_metrics=False)
        self.assertEqual(
            rig.get(Device.RIGETTI_CEPHEUS, Target.HELLINGER).chip,
            "Cepheus-1-108Q",
        )
        marrakesh_cost = predict_cost(r.footprint, chip=Device.IBM_MARRAKESH, shots=1024)
        self.assertEqual(marrakesh_cost.chip, "ibm_marrakesh")
        self.assertFalse(marrakesh_cost.unseen_chip)
        braket_ionq = calculate_braket_cost(Device.IONQ_FORTE, shots=100, tasks=2)
        self.assertEqual(braket_ionq.device, "Forte-1")

    def test_chip_and_target_selection_and_validation(self):
        r = predict(
            self.circuit,
            FakeKingston(),
            chips=("ibm_kingston", "provider_ibm", "pooled"),
            targets=("success", "success_adj"),
            target_chip="ibm_marrakesh",
            cost=False,
            quantum_specific_metrics=False,
        )
        self.assertEqual(
            list(r.quality),
            [
                "ibm_kingston/success",
                "ibm_kingston/success_adj",
                "provider_ibm/success",
                "provider_ibm/success_adj",
                "pooled/success",
                "pooled/success_adj",
            ],
        )
        self.assertEqual(r.quality["pooled/success"].target_chip, "ibm_marrakesh")
        self.assertIsNone(r.cost)
        self.assertIsNone(r.braket_cost)
        with self.assertRaises(ValueError):
            predict(self.circuit, FakeFez(), chips=("ibm_marrakesh",))

    def test_large_circuits_are_warned_about(self):
        big = QuantumCircuit(20, 20)
        big.h(0)
        for i in range(19):
            big.cx(i, i + 1)
        for _ in range(60):
            for i in range(19):
                big.cx(i, i + 1)
        big.measure(range(20), range(20))
        r = predict(big, FakeFez(), chips=("ibm_fez",), targets=("success",), cost=False)
        self.assertTrue(
            any(
                "more than the largest in training" in w
                for w in r.quality["ibm_fez/success"].warnings
            )
        )


class TestBarrierHandling(unittest.TestCase):
    """Training circuits always had a barrier before measuring; the footprint is sensitive to it."""

    @staticmethod
    def _ghz(barrier: bool) -> QuantumCircuit:
        qc = QuantumCircuit(5, 5)
        qc.h(0)
        for i in range(4):
            qc.cx(i, i + 1)
        if barrier:
            qc.barrier()
        qc.measure(range(5), range(5))
        return qc

    def test_barrier_is_added_before_final_measurements_when_missing(self):
        fixed, added = ensure_barrier(self._ghz(False))
        self.assertTrue(added)
        names = [i.operation.name for i in fixed.data]
        self.assertEqual(names[-6], "barrier")
        self.assertEqual(names[-5:], ["measure"] * 5)
        self.assertEqual(fixed.num_qubits, 5)

    def test_existing_barriers_and_gate_free_circuits_are_left_alone(self):
        qc = self._ghz(True)
        same, added = ensure_barrier(qc)
        self.assertFalse(added)
        self.assertIs(same, qc)
        only_measure = QuantumCircuit(2, 2)
        only_measure.measure(range(2), range(2))
        self.assertEqual(ensure_barrier(only_measure)[1], True)
        no_measure = QuantumCircuit(2)
        no_measure.h(0)
        self.assertEqual(ensure_barrier(no_measure)[1], False)

    def test_predict_matches_the_barrier_version_and_says_so(self):
        backend = FakeKingston()
        kw = {
            "chips": ("ibm_kingston",),
            "targets": ("success",),
            "cost": False,
            "quantum_specific_metrics": False,
        }
        plain = predict(self._ghz(False), backend, **kw)
        barred = predict(self._ghz(True), backend, **kw)
        self.assertAlmostEqual(
            plain.quality["ibm_kingston/success"].value,
            barred.quality["ibm_kingston/success"].value,
            places=9,
        )
        self.assertTrue(any("no barrier found" in w for w in plain.warnings))
        self.assertFalse(any("no barrier found" in w for w in barred.warnings))
        as_given = predict(self._ghz(False), backend, add_barrier=False, **kw)
        self.assertFalse(any("no barrier found" in w for w in as_given.warnings))
        self.assertTrue(
            any("outside the range" in w for w in as_given.quality["ibm_kingston/success"].warnings)
        )

    def test_circuit_that_compiles_to_nothing_is_refused_with_an_explanation(self):
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.h(0)
        qc.measure(range(2), range(2))
        with self.assertRaisesRegex(ValueError, "no gates"):
            predict(qc, FakeFez(), cost=False)


class TestPackaging(unittest.TestCase):
    """Models are plain JSON, load without heavy libraries, and are all present."""

    def test_models_are_bundled_as_json_only(self):
        files = sorted(p.name for p in DATA_DIR.iterdir())
        self.assertTrue(files and all(name.endswith(".json") for name in files))
        models = available_models()
        self.assertEqual(len(models), 26)
        self.assertIn("Cepheus-1-108Q/tvd", models)
        self.assertIn("ibm_fez/success_adj", models)
        self.assertIn("provider_ibm/hellinger", models)
        self.assertIn("pooled/hellinger", models)
        self.assertIn("cost/billed_seconds", models)

    def test_model_cards_describe_validation(self):
        card = model_card("ibm_kingston/success")
        self.assertEqual(card.chip, "ibm_kingston")
        self.assertGreater(card.trained_on_jobs, 1000)
        self.assertIn("b.two_qubit_gates", card.training_range)

        rigetti_card = model_card("Cepheus-1-108Q/tvd")
        self.assertEqual(rigetti_card.provider, "rigetti")
        self.assertEqual(rigetti_card.compilation, "portable_basis")
        self.assertIsNotNone(rigetti_card.same_chip_new_circuits)

        pooled_card = model_card("pooled/hellinger")
        self.assertEqual(pooled_card.regime, "circuit_chip")
        self.assertIsNotNone(pooled_card.unseen_chip_new_circuits)
        self.assertIn("ibm_marrakesh", pooled_card.prospective_by_backend)
        self.assertIn("Cepheus-1-108Q", pooled_card.prospective_by_backend)

    def test_import_does_not_load_training_libraries(self):
        """Inference needs NumPy only: no scikit-learn, XGBoost, LightGBM or joblib (pickle)."""
        code = (
            "import sys, qward.qaqs;"
            "print([m for m in ('sklearn', 'xgboost', 'lightgbm', 'joblib') if m in sys.modules])"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(out.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
