"""Loading the frozen QAQS models from their JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data" / "models"


class Device(StrEnum):
    """QPU devices and cross-chip model scopes supported by ``qward.qaqs``.

    Inherits from ``str``, so every member is directly interchangeable with its canonical string
    identifier (e.g. ``Device.RIGETTI_CEPHEUS == "Cepheus-1-108Q"``).
    """

    IBM_FEZ = "ibm_fez"
    IBM_KINGSTON = "ibm_kingston"
    IBM_MARRAKESH = "ibm_marrakesh"
    RIGETTI_CEPHEUS = "Cepheus-1-108Q"
    IONQ_FORTE = "Forte-1"
    IBM_SHARED = "provider_ibm"
    POOLED = "pooled"


class Target(StrEnum):
    """Execution-quality targets predicted by ``qward.qaqs``."""

    SUCCESS = "success"
    HELLINGER = "hellinger"
    TVD = "tvd"
    DSR = "dsr"
    SUCCESS_ADJ = "success_adj"


#: Quality targets and what they measure.
TARGETS: Dict[str, str] = {
    Target.SUCCESS: "Success rate",
    Target.HELLINGER: "Hellinger fidelity",
    Target.TVD: "Total variation distance",
    Target.DSR: "Differential success rate (DSR)",
    Target.SUCCESS_ADJ: "Chance-corrected success",
}
#: IBM-only scopes (require an IBM backend for ISA compilation).
IBM_SCOPES: Tuple[str, ...] = (Device.IBM_FEZ, Device.IBM_KINGSTON, Device.IBM_SHARED)
#: Rigetti scopes (compiled locally to Qiskit portable gates; no AWS credentials needed).
RIGETTI_SCOPES: Tuple[str, ...] = (Device.RIGETTI_CEPHEUS,)
#: Multi-provider pooled scope (uses one-hot chip indicators; supports unseen chips like Marrakesh).
POOLED_SCOPES: Tuple[str, ...] = (Device.POOLED,)
#: All quality model scopes bundled with QWARD.
SCOPES: Tuple[str, ...] = (
    Device.IBM_FEZ,
    Device.IBM_KINGSTON,
    Device.RIGETTI_CEPHEUS,
    Device.IBM_SHARED,
    Device.POOLED,
)
#: Alias for :data:`SCOPES` kept for convenience.
CHIPS: Tuple[str, ...] = SCOPES
#: Chips known to the pooled model's one-hot indicators (unseen chips set all indicators to 0).
POOLED_CHIPS: Tuple[str, ...] = (
    Device.IBM_FEZ,
    Device.IBM_KINGSTON,
    Device.RIGETTI_CEPHEUS,
    Device.IONQ_FORTE,
)
#: Targets for which lower is better.
LOWER_IS_BETTER = frozenset({Target.TVD})
#: Targets that did not reach the thesis threshold (R² >= 0.80) on new circuits.
UNRELIABLE_TARGETS = frozenset({Target.DSR})
H1_R2_THRESHOLD = 0.80

# Longest-first target suffixes so multi-word targets like ``success_adj`` parse unambiguously.
_TARGETS_BY_LENGTH: Tuple[str, ...] = tuple(sorted(TARGETS, key=len, reverse=True))


@dataclass(frozen=True)
class ModelCard:
    """What is known about a frozen model: how well it did and what it was trained on."""

    id: str
    chip: str
    target: str
    model_name: str
    features: Tuple[str, ...]
    trained_on_jobs: int
    unseen_circuit_r2: Optional[float]
    unseen_circuit_mae: Optional[float]
    same_chip_new_circuits: Optional[Mapping[str, Any]]
    unseen_chip_new_circuits: Optional[Mapping[str, Any]]
    training_range: Mapping[str, Mapping[str, Optional[float]]]
    provenance: Mapping[str, Any] = field(default_factory=dict)
    scope: str = ""
    regime: str = "circuit_only"
    provider: str = "ibm"
    compilation: str = "ibm_isa"
    unseen_circuit_r2_ci_low: Optional[float] = None
    unseen_circuit_r2_ci_high: Optional[float] = None
    unseen_circuit_verdict: Optional[str] = None
    prospective_by_backend: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@lru_cache(maxsize=None)
def load_model(model_id: str) -> Dict[str, Any]:
    """Raw JSON of one model, e.g. ``"ibm_fez/success"``, ``"Cepheus-1-108Q/tvd"``,
    ``"pooled/hellinger"`` or ``"cost/billed_seconds"``.
    """
    path = DATA_DIR / (model_id.replace("/", "_") + ".json")
    if not path.is_file():
        raise KeyError(f"Unknown QAQS model: {model_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def _quality_id(stem: str) -> str:
    for target in _TARGETS_BY_LENGTH:
        suffix = f"_{target}"
        if stem.endswith(suffix):
            return f"{stem[: -len(suffix)]}/{target}"
    chip, target = stem.rsplit("_", 1)
    return f"{chip}/{target}"


def available_models() -> List[str]:
    """Identifiers of every bundled model."""
    return sorted(
        p.stem.replace("_", "/", 1) if p.stem.startswith("cost_") else _quality_id(p.stem)
        for p in DATA_DIR.glob("*.json")
    )


def braket_devices() -> Dict[str, Dict[str, Any]]:
    """AWS Braket QPU pricing table bundled with the cost model, keyed by device id."""
    braket = load_model("cost/billed_seconds")["braket"]
    return {dev["id"]: dict(dev) for dev in braket["devices"]}


def model_card(model_id: str, target: Optional[str] = None) -> ModelCard:
    """The :class:`ModelCard` of a quality model.

    Accepts either a combined id (``model_card("ibm_fez/success")``) or separate
    device and target arguments (``model_card(Device.IBM_FEZ, Target.SUCCESS)``).
    """
    resolved = f"{model_id}/{target}" if target is not None else model_id
    raw = load_model(resolved)
    card = raw["card"]
    cv = card.get("unseenCircuitValidation", {})
    prospective = card.get("prospectiveValidation", {})
    return ModelCard(
        id=raw["id"],
        chip=raw["chip"],
        target=raw["target"],
        model_name=raw.get("modelLabel") or raw.get("modelName", raw.get("kind", "")),
        features=tuple(raw["features"]),
        trained_on_jobs=card["trainedOnJobs"],
        unseen_circuit_r2=cv.get("r2"),
        unseen_circuit_mae=cv.get("mae"),
        same_chip_new_circuits=prospective.get("sameChip"),
        unseen_chip_new_circuits=prospective.get("unseenChip"),
        training_range=card["trainingRange"],
        provenance=card.get("provenance", {}),
        scope=raw.get("scope", raw["chip"]),
        regime=raw.get("regime", "circuit_only"),
        provider=raw.get("provider", "ibm"),
        compilation=raw.get("compilation", "ibm_isa"),
        unseen_circuit_r2_ci_low=cv.get("r2CiLow"),
        unseen_circuit_r2_ci_high=cv.get("r2CiHigh"),
        unseen_circuit_verdict=cv.get("h1Verdict"),
        prospective_by_backend=prospective.get("byBackend", {}),
    )
