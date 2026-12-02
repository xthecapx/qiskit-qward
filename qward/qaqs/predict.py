"""QAQS inference: predict execution quality and cost from a circuit, before running it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qward.qaqs import _inference
from qward.qaqs.footprint import (
    as_row,
    compile_circuit,
    compiled_footprint,
    compute_portable_footprint,
    ensure_barrier,
    logical_footprint,
    normalize_ibm_chip_name,
    quantum_specific,
    resolve_braket_backend_name,
    scheduled_duration_seconds,
)
from qward.qaqs.models import (
    CHIPS,
    IBM_SCOPES,
    LOWER_IS_BETTER,
    TARGETS,
    UNRELIABLE_TARGETS,
    Device,
    braket_devices,
    load_model,
    model_card,
)
from qward.metrics.circuit_error_prediction import is_dynamic

#: Shots the IBM cost model was observed at. Other shot counts are extrapolated via physical terms.
VALIDATED_SHOTS = 1024
#: IBM's published rule of thumb, for comparison: ~2 s per job plus 350 µs per execution.
IBM_RULE_OVERHEAD_S = 2.0
IBM_RULE_PER_EXECUTION_S = 0.00035


@dataclass(frozen=True)
class QualityPrediction:
    """Predicted execution quality of one circuit under one model scope and target."""

    chip: str
    target: str
    value: float
    model: str
    #: R² of this model on circuits it never saw, in the thesis validation.
    validation_r2: Optional[float]
    #: Mean absolute error in the same validation.
    validation_mae: Optional[float]
    #: Verdict of the new-run test against the thesis threshold (R² >= 0.80).
    verdict: Optional[str]
    higher_is_better: bool
    warnings: Sequence[str] = field(default_factory=tuple)
    target_chip: Optional[str] = None

    @property
    def reliable(self) -> bool:
        """False when the model missed the thesis threshold or a warning applies."""
        return not self.warnings and self.verdict == "pass"


@dataclass(frozen=True)
class CostPrediction:
    """Predicted IBM Quantum billed QPU time and resource units (1 RU = 1 minute) of one job."""

    seconds: float
    resource_units: float
    billed_seconds: int
    shots: int
    ibm_rule_seconds: float
    mae_seconds: Optional[float]
    warnings: Sequence[str] = field(default_factory=tuple)
    physical_seconds: float = 0.0
    residual_seconds: float = 0.0
    residual_applied: bool = True
    chip: Optional[str] = None
    unseen_chip: bool = False
    ibm_rule_billed_seconds: int = 0
    ibm_rule_resource_units: float = 0.0
    estimated_usd: Optional[float] = None


@dataclass(frozen=True)
class BraketCost:
    """Exact deterministic AWS Braket on-demand QPU price (``task_usd + shots * shot_usd``)."""

    device: str
    name: str
    provider: str
    region: str
    shots: int
    tasks: int
    task_usd: float
    shot_usd: float
    per_task_usd: float
    task_fee_total_usd: float
    shot_fee_total_usd: float
    total_usd: float
    pricing_url: str


@dataclass(frozen=True)
class QAQSResult:
    """Footprint and predictions of one circuit."""

    footprint: Mapping[str, Any]
    quality: Mapping[str, QualityPrediction]
    cost: Optional[CostPrediction]
    backend: str
    warnings: Sequence[str] = field(default_factory=tuple)
    braket_cost: Optional[BraketCost] = None
    footprints: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def get(self, device: str, target: str) -> QualityPrediction:
        """Retrieve one quality prediction without building a ``"device/target"`` key.

        Accepts :class:`Device` / :class:`Target` enums or plain strings, e.g.
        ``result.get(Device.IBM_FEZ, Target.SUCCESS)``.

        Raises:
            KeyError: if the requested device/target was not computed in this result.
        """
        key = f"{device}/{target}"
        if key not in self.quality:
            available = ", ".join(sorted(self.quality))
            raise KeyError(f"Prediction {key!r} not in result; available: {available}")
        return self.quality[key]

    def quality_table(self) -> List[Dict[str, Any]]:
        """Predictions as a list of dictionaries, ready for ``pandas.DataFrame``."""
        return [
            {
                "chip": q.chip,
                "target_chip": q.target_chip,
                "target": q.target,
                "prediction": q.value,
                "model": q.model,
                "validation_r2": q.validation_r2,
                "validation_mae": q.validation_mae,
                "verdict": q.verdict,
                "higher_is_better": q.higher_is_better,
                "warnings": "; ".join(q.warnings),
            }
            for q in self.quality.values()
        ]

    def to_dataframe(
        self,
        *,
        device: Optional[str] = None,
        target: Optional[str] = None,
        full: bool = False,
    ) -> Any:
        """Quality predictions as a clean ``pandas.DataFrame``.

        Args:
            device: optional filter for one scope/device (e.g. ``Device.IBM_FEZ``).
            target: optional filter for one target (e.g. ``Target.SUCCESS``).
            full: include metadata columns (``target_chip``, ``model``, ``higher_is_better``,
                ``warnings``). Defaults to the compact summary columns.
        """
        import pandas as pd

        rows = self.quality_table()
        if device is not None:
            rows = [r for r in rows if r["chip"] == str(device)]
        if target is not None:
            rows = [r for r in rows if r["target"] == str(target)]
        columns = (
            [
                "chip",
                "target_chip",
                "target",
                "prediction",
                "model",
                "validation_r2",
                "validation_mae",
                "verdict",
                "higher_is_better",
                "warnings",
            ]
            if full
            else ["chip", "target", "prediction", "validation_r2", "validation_mae", "verdict"]
        )
        return pd.DataFrame(rows, columns=columns)

    def format_summary(self) -> str:
        """Render a human-readable summary of quality predictions, costs, and warnings."""
        qubits = self.footprint.get("qubits", self.footprint.get("a.num_qubits", "?"))
        two_q = self.footprint.get("b.two_qubit_gates", "?")
        depth = self.footprint.get("b.depth", "?")
        lines = [
            f"QAQS summary (backend={self.backend}, qubits={qubits}, "
            f"2q_gates={two_q}, depth={depth})",
            "",
            f"{'device':<16} {'target':<12} {'pred':>7} {'val_r2':>7} {'val_mae':>8}  verdict",
            "-" * 66,
        ]
        for q in self.quality.values():
            r2_str = f"{q.validation_r2:.3f}" if q.validation_r2 is not None else "   -  "
            mae_str = f"{q.validation_mae:.3f}" if q.validation_mae is not None else "    -  "
            verdict_str = q.verdict or "-"
            lines.append(
                f"{q.chip:<16} {q.target:<12} {q.value:7.3f} {r2_str:>7} {mae_str:>8}  {verdict_str}"
            )
        if self.cost is not None:
            c = self.cost
            usd = f", ${c.estimated_usd:.2f}" if c.estimated_usd is not None else ""
            chip_label = c.chip or "fallback"
            lines += [
                "",
                f"IBM cost ({chip_label}, {c.shots} shots): "
                f"{c.seconds:.3f} s -> {c.billed_seconds} s billed "
                f"({c.resource_units:.4f} RU{usd}; IBM rule {c.ibm_rule_seconds:.3f} s)",
            ]
        if self.braket_cost is not None:
            b = self.braket_cost
            lines += [
                "",
                f"AWS Braket cost ({b.name}, {b.region}, {b.tasks} task(s) x {b.shots} shots): "
                f"${b.total_usd:.4f} (${b.per_task_usd:.4f}/task)",
            ]
        if self.warnings:
            lines += ["", "Warnings:"] + [f"  - {w}" for w in self.warnings]
        return "\n".join(lines)

    def summary(self) -> "QAQSResult":
        """Print a readable summary of predictions and costs, and return ``self`` for chaining."""
        print(self.format_summary())
        return self


def _backend_name(backend: Any) -> str:
    if backend is None:
        return "Cepheus-1-108Q"
    if isinstance(backend, str):
        return resolve_braket_backend_name(backend) or backend
    name = getattr(backend, "name", None)
    return name() if callable(name) else str(name)


def _range_warnings(
    footprint: Mapping[str, Any], features: Iterable[str], training_range: Mapping[str, Any]
) -> List[str]:
    """Warnings for circuits larger than anything trained on, and for inputs outside their range."""
    notes = []
    for column, label in (
        ("b.two_qubit_gates", "two-qubit gates"),
        ("b.depth", "compiled depth"),
        ("a.num_qubits", "qubits"),
    ):
        bounds = training_range.get(column)
        value = footprint.get(column)
        if (
            bounds
            and bounds.get("max") is not None
            and isinstance(value, (int, float))
            and value > bounds["max"]
        ):
            notes.append(
                f"circuit has {value:g} {label}, more than the largest in training "
                f"({bounds['max']:g}); predictions for larger circuits were not reliable in validation"
            )
    outside = []
    for column in features:
        if column.startswith("chip."):
            continue
        bounds = training_range.get(column)
        value = footprint.get(column)
        if not bounds or bounds.get("min") is None or not isinstance(value, (int, float, bool)):
            continue
        value = float(value)
        if not math.isfinite(value):
            continue
        low, high = bounds["min"], bounds["max"]
        if value < low - 1e-9 * (1 + abs(low)) or value > high + 1e-9 * (1 + abs(high)):
            outside.append(f"{column} = {value:.3g} (training {low:.3g} to {high:.3g})")
    if outside:
        shown = "; ".join(outside[:3]) + (
            f"; and {len(outside) - 3} more" if len(outside) > 3 else ""
        )
        notes.append(
            f"{len(outside)} model input(s) outside the range seen in training: {shown}. "
            "The model has not seen circuits like this and the prediction may be unreliable"
        )
    return notes


def _quality(
    chip: str,
    target: str,
    footprint: Mapping[str, Any],
    size_notes: Sequence[str],
    *,
    target_chip: Optional[str] = None,
) -> QualityPrediction:
    model_id = f"{chip}/{target}"
    model = load_model(model_id)
    card = model_card(model_id)
    row = as_row(footprint, list(model["features"]), target_chip=target_chip)
    value = float(np.clip(_inference.predict_quality(model, row)[0], *model["clip"]))
    notes: List[str] = list(size_notes)
    qs = [f for f in model["features"] if f.startswith("a.quantum_specific.")]
    if qs and footprint.get("a.quantum_specific_present", 0.0) != 1.0:
        notes.append(
            "quantum-specific metrics are missing (circuit above 8 qubits, dynamic, or PyTorch not "
            "installed); the model fills them with the training median"
        )
    if target in UNRELIABLE_TARGETS:
        notes.append(
            "DSR predictions missed the thesis threshold (R² >= 0.80) on new circuits; treat as "
            "indicative"
        )
    if chip == "pooled" and target_chip == "Forte-1":
        notes.append(
            "IonQ Forte-1 had only 7 training jobs in the thesis dataset; pooled predictions for "
            "Forte-1 are exploratory"
        )
    new = (
        (card.prospective_by_backend.get(target_chip) if target_chip else None)
        or card.same_chip_new_circuits
        or card.unseen_chip_new_circuits
        or {}
    )
    return QualityPrediction(
        chip=chip,
        target=target,
        value=value,
        model=card.model_name,
        validation_r2=new.get("r2", card.unseen_circuit_r2),
        validation_mae=new.get("mae", card.unseen_circuit_mae),
        verdict=new.get("h1Verdict", card.unseen_circuit_verdict),
        higher_is_better=target not in LOWER_IS_BETTER,
        warnings=tuple(notes),
        target_chip=target_chip if chip == "pooled" else chip,
    )


def calculate_braket_cost(
    device: str = Device.RIGETTI_CEPHEUS,
    *,
    shots: int = VALIDATED_SHOTS,
    tasks: int = 1,
) -> BraketCost:
    """Exact AWS Braket on-demand price: ``tasks * (task_usd + shots * shot_usd)``.

    Args:
        device: :attr:`Device.RIGETTI_CEPHEUS` (``"Cepheus-1-108Q"`` / ``"rigetti"``) or
            :attr:`Device.IONQ_FORTE` (``"Forte-1"`` / ``"ionq"``), or the full AWS Braket ARN.
        shots: number of shots per quantum task (>= 0).
        tasks: number of quantum tasks (>= 1).

    Raises:
        ValueError: for IBM/unknown device ids or negative shots / non-positive tasks.
    """
    if shots < 0:
        raise ValueError(f"shots must be >= 0, got {shots}")
    if tasks < 1:
        raise ValueError(f"tasks must be >= 1, got {tasks}")
    devices = braket_devices()
    if str(device) in {
        Device.IBM_FEZ,
        Device.IBM_KINGSTON,
        Device.IBM_MARRAKESH,
        Device.IBM_SHARED,
    }:
        raise ValueError(
            f"{device!r} is an IBM Quantum device; use predict_cost() for IBM Resource Unit (RU) "
            f"pricing, or pass an AWS Braket device ({sorted(devices)})."
        )
    canonical = resolve_braket_backend_name(device)
    if canonical is None or canonical not in devices:
        raise ValueError(
            f"Unknown AWS Braket device {device!r}; supported devices: {sorted(devices)}"
        )
    dev = devices[canonical]
    braket_meta = load_model("cost/billed_seconds")["braket"]
    task_usd = float(dev["taskUsd"])
    shot_usd = float(dev["shotUsd"])
    per_task = task_usd + shots * shot_usd
    task_total = tasks * task_usd
    shot_total = tasks * shots * shot_usd
    return BraketCost(
        device=canonical,
        name=str(dev["name"]),
        provider=str(dev["provider"]),
        region=str(dev["region"]),
        shots=int(shots),
        tasks=int(tasks),
        task_usd=task_usd,
        shot_usd=shot_usd,
        per_task_usd=per_task,
        task_fee_total_usd=task_total,
        shot_fee_total_usd=shot_total,
        total_usd=task_total + shot_total,
        pricing_url=str(braket_meta["pricingUrl"]),
    )


def predict_cost(
    footprint: Mapping[str, Any],
    *,
    shots: int = VALIDATED_SHOTS,
    chip: Optional[str] = None,
    twirling: bool = False,
    dynamical_decoupling: bool = False,
    price_per_ru: Optional[float] = None,
) -> CostPrediction:
    """Predict IBM Quantum billed QPU time and resource units (1 RU = 1 minute) from a footprint.

    Uses per-chip physical per-shot offsets for ``ibm_fez``, ``ibm_kingston`` and
    ``ibm_marrakesh`` (falling back to the job-weighted average for unseen IBM chips). The
    gradient-boosted residual is applied only at shot counts seen in training (1,024); other shot
    counts extrapolate via physical scaling alone.

    Args:
        footprint: dictionary produced by :func:`compute_footprint`.
        shots: number of shots (validated at 1,024; other counts are extrapolated).
        chip: optional IBM chip name (e.g. ``"ibm_fez"``, ``"ibm_kingston"``, ``"ibm_marrakesh"``).
            Inferred from ``footprint["backend"]`` when omitted.
        twirling: whether gate twirling is enabled on the job.
        dynamical_decoupling: whether dynamical decoupling is enabled on the job.
        price_per_ru: optional USD price per Resource Unit to compute ``estimated_usd``.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if price_per_ru is not None and price_per_ru < 0:
        raise ValueError(f"price_per_ru must be >= 0, got {price_per_ru}")
    model = load_model("cost/billed_seconds")
    resolved_chip = normalize_ibm_chip_name(chip if chip is not None else footprint.get("backend"))
    dyn = bool(footprint.get("dynamic", False))
    duration = footprint.get("duration_s")
    values: Dict[str, Any] = {
        "shots": shots,
        "duration_s": float("nan") if duration is None else float(duration),
        "twirling": float(twirling),
        "dynamic": float(dyn),
        "dynamical_decoupling": float(dynamical_decoupling),
    }
    for column in model["features"]:
        values.setdefault(column, footprint.get(column, float("nan")))
    out = _inference.predict_cost(
        model,
        {k: np.asarray([float(v) if v is not None else float("nan")]) for k, v in values.items()},
        chips=[resolved_chip],
    )
    seconds = float(out["billed_seconds"][0])
    physical_seconds = float(out["physical"][0])
    residual_seconds = float(out["residual"][0])
    residual_applied = bool(out["residual_applied"][0])
    unseen_chip = bool(out["unseen_chip"][0])
    seconds_per_ru = float(model["secondsPerRu"])
    resource_units = seconds / seconds_per_ru

    ibm_rule = model.get("ibmRule", {})
    rule_overhead = float(ibm_rule.get("overheadSeconds", IBM_RULE_OVERHEAD_S))
    rule_per_exec = float(ibm_rule.get("perExecutionSeconds", IBM_RULE_PER_EXECUTION_S))
    ibm_rule_seconds = rule_overhead + rule_per_exec * shots

    notes: List[str] = []
    if not residual_applied:
        notes.append(
            f"cost was only measured at {VALIDATED_SHOTS} shots; {shots} shots uses IBM's "
            "physical scaling formula without the 1,024-shot residual and is not validated"
        )
    if unseen_chip:
        notes.append(
            f"chip {resolved_chip!r} has no fitted per-shot offset; using the job-weighted "
            "fallback constant (may shift billed time by a few milliseconds)"
        )
    if dyn:
        notes.append(
            "dynamic circuits are not scheduled; the scheduled duration is replaced by the "
            "training median"
        )
    card = model["card"]
    return CostPrediction(
        seconds=seconds,
        resource_units=resource_units,
        billed_seconds=max(1, int(math.ceil(seconds - 1e-9))),
        shots=int(shots),
        ibm_rule_seconds=ibm_rule_seconds,
        mae_seconds=card["newRunValidation"]["all"]["maeSeconds"],
        warnings=tuple(notes),
        physical_seconds=physical_seconds,
        residual_seconds=residual_seconds,
        residual_applied=residual_applied,
        chip=resolved_chip,
        unseen_chip=unseen_chip,
        ibm_rule_billed_seconds=max(1, int(math.ceil(ibm_rule_seconds - 1e-9))),
        ibm_rule_resource_units=ibm_rule_seconds / seconds_per_ru,
        estimated_usd=(resource_units * float(price_per_ru)) if price_per_ru is not None else None,
    )


def _resolve_scopes(
    backend: Any,
    chips: Optional[Sequence[str]],
    targets: Sequence[str],
) -> tuple[Optional[str], bool, tuple[str, ...]]:
    """Validate backend, scopes and targets and return ``(braket_name, is_braket, scopes)``."""
    braket_name = resolve_braket_backend_name(backend)
    is_braket_mode = backend is None or braket_name is not None
    if not is_braket_mode and isinstance(backend, str):
        raise ValueError(
            f"Unknown string backend {backend!r}; pass an IBM Qiskit backend (e.g. FakeFez()) "
            "or a Braket device name ('Cepheus-1-108Q', 'rigetti', 'Forte-1', 'ionq')."
        )
    if chips is None:
        if is_braket_mode:
            selected: tuple[str, ...] = (
                ("pooled",) if braket_name == "Forte-1" else ("Cepheus-1-108Q", "pooled")
            )
        else:
            selected = CHIPS
    else:
        selected = tuple(chips)
    unknown = [c for c in selected if c not in CHIPS] + [t for t in targets if t not in TARGETS]
    if unknown:
        raise ValueError(
            f"Unknown chips or targets: {unknown}; use chips {CHIPS} and targets {tuple(TARGETS)}"
        )
    if is_braket_mode:
        needs_ibm = [c for c in selected if c in IBM_SCOPES]
        if needs_ibm:
            raise ValueError(
                f"IBM model scopes {needs_ibm} require an IBM backend (e.g. FakeFez() or a real "
                "IBM Runtime backend); omit IBM scopes or pass an IBM backend."
            )
    return braket_name, is_braket_mode, selected


def _build_footprints(
    working: QuantumCircuit,
    backend: Any,
    *,
    is_braket_mode: bool,
    braket_name: Optional[str],
    ibm_chip_name: Optional[str],
    selected_chips: Sequence[str],
    quantum_specific_metrics: bool,
    barrier_added: bool,
) -> Dict[str, Dict[str, Any]]:
    """Compute logical & quantum-specific metrics once, plus IBM ISA / portable footprints."""
    logical = logical_footprint(working)
    qs = (
        quantum_specific(working)
        if quantum_specific_metrics
        else {"a.quantum_specific_present": 0.0}
    )
    footprints: Dict[str, Dict[str, Any]] = {}
    if not is_braket_mode:
        isa = compile_circuit(working, backend)
        footprints["ibm_isa"] = {
            **logical,
            **qs,
            **compiled_footprint(isa),
            "duration_s": scheduled_duration_seconds(isa, backend),
            "dynamic": bool(is_dynamic(working)),
            "qubits": int(working.num_qubits),
            "barrier_added": barrier_added,
            "compilation": "ibm_isa",
            "backend": ibm_chip_name,
        }
    if is_braket_mode or ("Cepheus-1-108Q" in selected_chips):
        portable_fp = compute_portable_footprint(
            working,
            quantum_specific_metrics=quantum_specific_metrics,
            add_barrier=False,
            backend_name=braket_name or "Cepheus-1-108Q",
            logical=logical,
            qs=qs,
        )
        portable_fp["barrier_added"] = barrier_added
        footprints["portable_basis"] = portable_fp
    return footprints


def predict(
    circuit: QuantumCircuit,
    backend: Any = None,
    *,
    chips: Optional[Sequence[str]] = None,
    targets: Sequence[str] = tuple(TARGETS),
    target_chip: Optional[str] = None,
    cost: bool = True,
    shots: int = VALIDATED_SHOTS,
    twirling: bool = False,
    dynamical_decoupling: bool = False,
    price_per_ru: Optional[float] = None,
    tasks: int = 1,
    quantum_specific_metrics: bool = True,
    add_barrier: bool = True,
) -> QAQSResult:
    """Predict execution quality and billed cost of ``circuit`` before running it.

    Supports both IBM Quantum backends (real or fake, e.g. ``FakeFez()``) and Rigetti / AWS
    Braket targets (``backend="Cepheus-1-108Q"``, ``"rigetti"``, or ``backend=None``). Rigetti
    models compile locally to portable Qiskit gates and require no AWS credentials.

    Args:
        circuit: the logical circuit (measurements included).
        backend: an IBM Qiskit backend (real or fake like ``FakeFez()``), a Braket device name
            (``"Cepheus-1-108Q"``, ``"rigetti"``, ``"Forte-1"``, ``"ionq"``), or ``None`` (runs
            Rigetti / portable-basis models locally).
        chips: which model scopes to run, from ``("ibm_fez", "ibm_kingston", "Cepheus-1-108Q",
            "provider_ibm", "pooled")``. Defaults to all 5 scopes when an IBM backend is given,
            ``("Cepheus-1-108Q", "pooled")`` for Rigetti / ``None``, or ``("pooled",)`` for IonQ.
        targets: quality targets, from ``("success", "hellinger", "tvd", "dsr", "success_adj")``.
        target_chip: chip identifier passed to the ``pooled`` model's one-hot chip indicators
            (inferred from ``backend`` when omitted; unseen chips such as ``"ibm_marrakesh"``
            set all indicators to 0).
        cost: also compute execution cost (IBM RU prediction for IBM backends, exact AWS Braket
            USD price when Rigetti / Braket is targeted).
        shots: shots for cost estimation (IBM cost validated at 1,024; Braket price is exact).
        twirling: whether IBM gate twirling is enabled (IBM cost only).
        dynamical_decoupling: whether IBM dynamical decoupling is enabled (IBM cost only).
        price_per_ru: optional USD price per IBM Resource Unit.
        tasks: number of AWS Braket quantum tasks for ``braket_cost``.
        quantum_specific_metrics: compute PyTorch-based metrics when possible (up to 8 qubits).
        add_barrier: add one barrier before final measurements when none is present.

    Raises:
        ValueError: for unknown scopes/targets, IBM scopes requested without an IBM backend,
            or circuits that compile to no gates.
    """
    braket_name, is_braket_mode, selected_chips = _resolve_scopes(backend, chips, targets)
    working, barrier_added = ensure_barrier(circuit) if add_barrier else (circuit, False)
    name = _backend_name(backend)
    ibm_chip_name = None if is_braket_mode else normalize_ibm_chip_name(backend)

    notes: List[str] = []
    if barrier_added:
        notes.append(
            "no barrier found: added one before the final measurements, as in every training "
            "circuit (the footprint is sensitive to it; pass add_barrier=False to predict the "
            "circuit as given)"
        )
    if not is_braket_mode and name.startswith("fake"):
        notes.append(
            "compiled for a fake backend: two-qubit gate counts matched the real chips in "
            "validation, but compiled depth can differ by up to ~12%; use a real backend for "
            "the closest footprint"
        )

    footprints = _build_footprints(
        working,
        backend,
        is_braket_mode=is_braket_mode,
        braket_name=braket_name,
        ibm_chip_name=ibm_chip_name,
        selected_chips=selected_chips,
        quantum_specific_metrics=quantum_specific_metrics,
        barrier_added=barrier_added,
    )
    primary_footprint = footprints["portable_basis"] if is_braket_mode else footprints["ibm_isa"]
    resolved_pooled_chip = (
        target_chip
        if target_chip is not None
        else ((braket_name or "Cepheus-1-108Q") if is_braket_mode else ibm_chip_name)
    )

    quality: Dict[str, QualityPrediction] = {}
    for scope in selected_chips:
        if scope == "Cepheus-1-108Q":
            fp, scope_target_chip = footprints["portable_basis"], "Cepheus-1-108Q"
        elif scope == "pooled":
            use_portable = (
                resolved_pooled_chip in {"Cepheus-1-108Q", "Forte-1"}
                and "portable_basis" in footprints
            )
            fp = footprints["portable_basis"] if use_portable else primary_footprint
            scope_target_chip = resolved_pooled_chip
        else:
            fp = footprints["ibm_isa"]
            scope_target_chip = ibm_chip_name if scope == "provider_ibm" else scope
        for target in targets:
            model = load_model(f"{scope}/{target}")
            size_notes = _range_warnings(
                fp, model["features"], model_card(f"{scope}/{target}").training_range
            )
            quality[f"{scope}/{target}"] = _quality(
                scope, target, fp, size_notes, target_chip=scope_target_chip
            )

    cost_prediction = (
        predict_cost(
            footprints["ibm_isa"],
            shots=shots,
            chip=ibm_chip_name,
            twirling=twirling,
            dynamical_decoupling=dynamical_decoupling,
            price_per_ru=price_per_ru,
        )
        if cost and not is_braket_mode
        else None
    )
    braket_device = (
        (braket_name or "Cepheus-1-108Q")
        if is_braket_mode
        else ("Cepheus-1-108Q" if "Cepheus-1-108Q" in selected_chips else None)
    )
    braket_prediction = (
        calculate_braket_cost(braket_device, shots=shots, tasks=tasks)
        if cost and braket_device is not None
        else None
    )

    return QAQSResult(
        footprint=primary_footprint,
        quality=quality,
        cost=cost_prediction,
        backend=name,
        warnings=tuple(notes),
        braket_cost=braket_prediction,
        footprints=footprints,
    )
