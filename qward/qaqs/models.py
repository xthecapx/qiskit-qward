"""Loading the frozen QAQS models from their JSON files."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data" / "models"

#: Quality targets and what they measure.
TARGETS: Dict[str, str] = {
    "success": "Success rate",
    "hellinger": "Hellinger fidelity",
    "tvd": "Total variation distance",
    "dsr": "Differential success rate (DSR)",
    "success_adj": "Chance-corrected success",
}
#: IBM-only scopes (require an IBM backend for ISA compilation).
IBM_SCOPES: Tuple[str, ...] = ("ibm_fez", "ibm_kingston", "provider_ibm")
#: Rigetti scopes (compiled locally to Qiskit portable gates; no AWS credentials needed).
RIGETTI_SCOPES: Tuple[str, ...] = ("Cepheus-1-108Q",)
#: Multi-provider pooled scope (uses one-hot chip indicators; supports unseen chips like Marrakesh).
POOLED_SCOPES: Tuple[str, ...] = ("pooled",)
#: All quality model scopes bundled with QWARD.
SCOPES: Tuple[str, ...] = (
    "ibm_fez",
    "ibm_kingston",
    "Cepheus-1-108Q",
    "provider_ibm",
    "pooled",
)
#: Alias for :data:`SCOPES` kept for convenience.
CHIPS: Tuple[str, ...] = SCOPES
#: Chips known to the pooled model's one-hot indicators (unseen chips set all indicators to 0).
POOLED_CHIPS: Tuple[str, ...] = ("ibm_fez", "ibm_kingston", "Cepheus-1-108Q", "Forte-1")
#: Targets for which lower is better.
LOWER_IS_BETTER = frozenset({"tvd"})
#: Targets that did not reach the thesis threshold (R² >= 0.80) on new circuits.
UNRELIABLE_TARGETS = frozenset({"dsr"})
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


def model_card(model_id: str) -> ModelCard:
    """The :class:`ModelCard` of a quality model."""
    raw = load_model(model_id)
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
