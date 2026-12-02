"""QAQS: predict execution quality and cost of a quantum circuit before running it.

    from qward.qaqs import Device, Target, predict, calculate_braket_cost
    result = predict(circuit, backend)                    # IBM backend, FakeFez(), or Device.RIGETTI_CEPHEUS
    result.summary()                                      # print quality + IBM RU + Braket USD summary
    result.get(Device.IBM_FEZ, Target.SUCCESS)            # typed prediction lookup
    result.to_dataframe()                                 # clean DataFrame of quality predictions
    result.cost                                           # IBM Quantum billed QPU time & Resource Units (RU)
    result.braket_cost                                    # exact AWS Braket on-demand USD price

The models are frozen results of the thesis "Pre-runtime Structural Analysis for Quantum
Software Quality": circuit-footprint quality models for IBM Fez, IBM Kingston, Rigetti
Cepheus-1-108Q, the shared IBM provider model, and the multi-provider pooled model, plus the
IBM HybridCostModel (with per-chip offsets and RU conversion) and the exact AWS Braket tariff
calculator. They ship as plain JSON, run on NumPy alone, and never load pickled code.
"""

from qward.qaqs.footprint import (
    PORTABLE_BASIS_GATES,
    compile_circuit,
    compile_portable_circuit,
    compute_footprint,
    compute_portable_footprint,
)
from qward.qaqs.models import (
    CHIPS,
    IBM_SCOPES,
    POOLED_CHIPS,
    POOLED_SCOPES,
    RIGETTI_SCOPES,
    SCOPES,
    TARGETS,
    Device,
    ModelCard,
    Target,
    available_models,
    braket_devices,
    model_card,
)
from qward.qaqs.predict import (
    VALIDATED_SHOTS,
    BraketCost,
    CostPrediction,
    QAQSResult,
    QualityPrediction,
    calculate_braket_cost,
    predict,
    predict_cost,
)

__all__ = [
    "CHIPS",
    "IBM_SCOPES",
    "POOLED_CHIPS",
    "POOLED_SCOPES",
    "PORTABLE_BASIS_GATES",
    "RIGETTI_SCOPES",
    "SCOPES",
    "TARGETS",
    "VALIDATED_SHOTS",
    "BraketCost",
    "CostPrediction",
    "Device",
    "ModelCard",
    "QAQSResult",
    "QualityPrediction",
    "Target",
    "available_models",
    "braket_devices",
    "calculate_braket_cost",
    "compile_circuit",
    "compile_portable_circuit",
    "compute_footprint",
    "compute_portable_footprint",
    "model_card",
    "predict",
    "predict_cost",
]
