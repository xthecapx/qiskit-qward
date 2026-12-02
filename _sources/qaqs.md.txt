# QAQS: predict circuit quality and cost before running

`qward.qaqs` predicts how well a circuit will run on **IBM Quantum** (`ibm_fez`, `ibm_kingston`,
and unseen IBM chips such as `ibm_marrakesh`) and **Rigetti** (`Cepheus-1-108Q` via AWS Braket),
and what the job will cost, from the circuit alone. It computes the circuit's *footprint*
(pre-runtime metrics of the logical and compiled circuit) and applies frozen circuit-footprint
models trained on 2,564 real QPU executions (2,409 IBM + 148 Rigetti + 7 IonQ).

```python
from qiskit_ibm_runtime.fake_provider import FakeFez
from qward.qaqs import Device, Target, calculate_braket_cost, predict, predict_cost

# IBM + Rigetti predictions together (IBM backend used for IBM ISA; Rigetti compiled locally)
result = predict(circuit, FakeFez(), price_per_ru=96.0)
result.summary()                                     # formatted quality + IBM RU + Braket USD
df = result.to_dataframe()                           # clean DataFrame (supports device=/target=)

result.get(Device.IBM_FEZ, Target.SUCCESS)           # IBM Fez prediction + validation score
result.get(Device.IBM_SHARED, Target.HELLINGER)      # shared IBM model (for unseen IBM chips)
result.get(Device.POOLED, Target.HELLINGER)          # cross-chip pooled model
result.get(Device.RIGETTI_CEPHEUS, Target.TVD)       # Rigetti Cepheus-1-108Q prediction
result.cost                                          # IBM billed QPU seconds & Resource Units (RU)
result.braket_cost                                   # exact AWS Braket USD price for Cepheus-1-108Q

# Rigetti-only prediction (no IBM backend or AWS credentials needed)
rigetti = predict(circuit, Device.RIGETTI_CEPHEUS)   # same as predict(circuit)
rigetti.get(Device.RIGETTI_CEPHEUS, Target.HELLINGER)
rigetti.braket_cost.total_usd

# Standalone cost calculators
predict_cost(result.footprint, chip=Device.IBM_MARRAKESH, shots=4096, price_per_ru=96.0)
calculate_braket_cost(Device.RIGETTI_CEPHEUS, shots=1024, tasks=10)
calculate_braket_cost(Device.IONQ_FORTE, shots=100, tasks=1)
```

## Install

```bash
pip install qiskit-qward              # footprint and predictions
pip install "qiskit-qward[torch]"     # optional: quantum-specific metrics (PyTorch)
```

Inference needs NumPy only (supporting Ridge, RBF SVR, Random Forest, Gradient Boosting,
XGBoost, LightGBM, and Stacking ensembles). The 26 models ship as plain JSON inside the package,
never pickles, so installing or loading QWARD does not execute model code.

## What is predicted

### Quality models (25 circuit-footprint models; no calibration inputs)

| Scope | Compilation | Targets | Use |
| --- | --- | --- | --- |
| `ibm_fez` | IBM ISA | `success`, `hellinger`, `tvd`, `dsr`, `success_adj` | Per-chip IBM Fez |
| `ibm_kingston` | IBM ISA | `success`, `hellinger`, `tvd`, `dsr`, `success_adj` | Per-chip IBM Kingston |
| `Cepheus-1-108Q` | Portable basis (local) | `success`, `hellinger`, `tvd`, `dsr`, `success_adj` | Per-chip Rigetti Cepheus-1-108Q |
| `provider_ibm` | IBM ISA | `success`, `hellinger`, `tvd`, `dsr`, `success_adj` | Unseen IBM chips (validated on Marrakesh) |
| `pooled` | Per backend | `success`, `hellinger`, `tvd`, `dsr`, `success_adj` | Cross-chip model with chip indicators (validated on Marrakesh and Rigetti) |

Each prediction carries the score of its model on circuits it had never seen (from the thesis
prospective validation and unseen-circuit CV). `dsr` missed the thesis R² >= 0.80 threshold and
is flagged as unreliable.

### Cost models (IBM RU + AWS Braket fixed calculator)

| Provider | API | Method | Notes |
| --- | --- | --- | --- |
| IBM Quantum | `result.cost` / `predict_cost(...)` | Hybrid physical + GBR residual | Per-chip per-shot offsets (`ibm_fez`, `ibm_kingston`, `ibm_marrakesh`, plus fallback for unseen IBM chips). Reports seconds, billed whole seconds, Resource Units (1 RU = 1 minute), IBM rule of thumb, and optional USD via `price_per_ru`. Residual is applied only at 1,024 shots; other shot counts use physical scaling alone. |
| AWS Braket | `result.braket_cost` / `calculate_braket_cost(...)` | Exact tariff (`task_usd + shots * shot_usd`) | Rigetti `Cepheus-1-108Q` (`$0.30/task + $0.000425/shot`, `us-west-1`) and IonQ `Forte-1` (`$0.30/task + $0.08/shot`, `us-east-1`). |

## Reading the warnings

`predict` and `predict_cost` warn instead of guessing when:

* the circuit has more two-qubit gates, depth or qubits than anything in training;
* a model input is outside the range seen in training;
* quantum-specific metrics are missing (circuit wider than 8 qubits, dynamic, or PyTorch absent);
* the backend is a fake IBM backend, so compiled depth can differ from the real chip by up to ~12%;
* IBM cost is estimated at a shot count other than 1,024 (physical scaling only, residual omitted)
  or for an IBM chip without a fitted per-shot offset (job-weighted fallback used);
* the circuit has no barrier (one is added before final measurements, as in every training
  circuit; pass `add_barrier=False` to disable);
* `pooled` is evaluated on `Forte-1` (only 7 training jobs; exploratory).

## How it was validated

`tests/test_qaqs.py` checks offline that:

* pure-NumPy inference reproduces the original scikit-learn, XGBoost, and LightGBM predictions
  on all 25 quality models (`atol=1e-5`) and the IBM `HybridCostModel` at 1,024 shots, 4,096
  shots, and unseen-chip fallback (`atol=1e-9`);
* the footprint and portable-basis compilation reproduce the stored features and frozen-model
  predictions on 35 real validation circuits across IBM Fez, IBM Kingston, unseen IBM Marrakesh,
  and Rigetti Cepheus-1-108Q.
