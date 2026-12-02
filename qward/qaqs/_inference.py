"""Pure-NumPy inference for the frozen QAQS models.

The models were trained with scikit-learn, XGBoost and LightGBM and exported to plain JSON
(tree arrays, support vectors, linear weights, medians). Inference here needs only NumPy, so
QWARD stays light and loading a model never executes pickled code.

Supported estimator nodes: ``pipeline``, ``imputer``, ``scaler``, ``ridge``, ``svr`` (RBF),
``tree`` (scikit-learn), ``rf``, ``gbr``, ``lgbm``, ``xgb``, and ``stacking``.

``tests/test_qaqs.py`` checks every prediction against the original fitted model output on
stored feature rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


def _impute(matrix: np.ndarray, statistics: Sequence[float]) -> np.ndarray:
    """Replace NaN with training medians (``SimpleImputer(strategy="median")``)."""
    out = np.array(matrix, dtype=float, copy=True)
    fill = np.asarray(statistics, dtype=float)
    mask = np.isnan(out)
    if mask.any():
        out[mask] = np.broadcast_to(fill, out.shape)[mask]
    return out


def _scale(matrix: np.ndarray, mean: Sequence[float], scale: Sequence[float]) -> np.ndarray:
    """Standardize columns (``StandardScaler``), leaving zero-variance columns at 0."""
    m = np.asarray(mean, dtype=float)
    s = np.asarray(scale, dtype=float)
    safe = np.where(s != 0.0, s, 1.0)
    out = (matrix - m) / safe
    zero_cols = s == 0.0
    if zero_cols.any():
        out[:, zero_cols] = 0.0
    return out


def _sklearn_tree_values(tree: Mapping[str, Any], matrix: np.ndarray) -> np.ndarray:
    """Evaluate one scikit-learn binary tree on every row; ``x[feature] <= threshold`` goes left."""
    # scikit-learn casts inputs to float32 before walking trees.
    x32 = matrix.astype(np.float32).astype(float)
    left = np.asarray(tree["left"])
    right = np.asarray(tree["right"])
    feature = np.asarray(tree["feature"])
    threshold = np.asarray(tree["threshold"], dtype=float)
    value = np.asarray(tree["value"], dtype=float)
    node = np.zeros(len(x32), dtype=int)
    active = left[node] != -1
    while active.any():
        idx = np.flatnonzero(active)
        n = node[idx]
        go_left = x32[idx, feature[n]] <= threshold[n]
        node[idx] = np.where(go_left, left[n], right[n])
        active = left[node] != -1
    return value[node]


def _lgbm_tree_values(tree: Mapping[str, Any], matrix: np.ndarray) -> np.ndarray:
    """Evaluate one LightGBM tree; ``x <= threshold`` in float64 goes left, NaN uses defaultLeft."""
    left = np.asarray(tree["left"])
    right = np.asarray(tree["right"])
    feature = np.asarray(tree["feature"])
    threshold = np.asarray(tree["threshold"], dtype=float)
    default_left = np.asarray(tree["defaultLeft"], dtype=bool)
    value = np.asarray(tree["value"], dtype=float)
    node = np.zeros(len(matrix), dtype=int)
    active = feature[node] >= 0
    while active.any():
        idx = np.flatnonzero(active)
        n = node[idx]
        vals = matrix[idx, feature[n]]
        is_nan = np.isnan(vals)
        go_left = np.where(is_nan, default_left[n], vals <= threshold[n])
        node[idx] = np.where(go_left, left[n], right[n])
        active = feature[node] >= 0
    return value[node]


def _xgb_tree_values(tree: Mapping[str, Any], x32: np.ndarray) -> np.ndarray:
    """Evaluate one XGBoost tree; strict ``x < threshold`` in float32 goes to ``yes``."""
    yes = np.asarray(tree["yes"])
    no = np.asarray(tree["no"])
    missing = np.asarray(tree["missing"])
    feature = np.asarray(tree["feature"])
    threshold = np.asarray(tree["threshold"], dtype=np.float32)
    value = np.asarray(tree["value"], dtype=float)
    node = np.zeros(len(x32), dtype=int)
    active = feature[node] >= 0
    while active.any():
        idx = np.flatnonzero(active)
        n = node[idx]
        vals = x32[idx, feature[n]]
        is_nan = np.isnan(vals)
        next_non_nan = np.where(vals < threshold[n], yes[n], no[n])
        node[idx] = np.where(is_nan, missing[n], next_non_nan)
        active = feature[node] >= 0
    return value[node]


def eval_estimator(node: Mapping[str, Any], matrix: np.ndarray) -> np.ndarray:
    """Evaluate any serialized estimator node on 2-D float matrix ``matrix``."""
    kind = node["kind"]
    if kind == "pipeline":
        cur = np.asarray(matrix, dtype=float)
        for step in node["steps"]:
            sk = step["kind"]
            if sk == "imputer":
                cur = _impute(cur, step["medians"])
            elif sk == "scaler":
                cur = _scale(cur, step["mean"], step["scale"])
            else:
                return eval_estimator(step, cur)
        raise ValueError("Serialized pipeline ended without a final estimator")
    if kind == "ridge":
        coef = np.asarray(node["coef"], dtype=float)
        return np.asarray(matrix, dtype=float) @ coef + float(node["intercept"])
    if kind == "svr":
        values = np.asarray(matrix, dtype=float)
        sv = np.asarray(node["sv"], dtype=float)
        sq = (values**2).sum(1)[:, None] + (sv**2).sum(1)[None, :] - 2.0 * (values @ sv.T)
        k = np.exp(-float(node["gamma"]) * np.maximum(sq, 0.0))
        return k @ np.asarray(node["dualCoef"], dtype=float) + float(node["intercept"])
    if kind == "tree":
        return _sklearn_tree_values(node, np.asarray(matrix, dtype=float))
    if kind == "rf":
        values = np.asarray(matrix, dtype=float)
        return np.mean([_sklearn_tree_values(t, values) for t in node["trees"]], axis=0)
    if kind == "gbr":
        values = np.asarray(matrix, dtype=float)
        total = np.full(len(values), float(node["init"]), dtype=float)
        lr = float(node["lr"])
        for tree in node["trees"]:
            total += lr * _sklearn_tree_values(tree, values)
        return total
    if kind == "lgbm":
        values = np.asarray(matrix, dtype=float)
        total = np.zeros(len(values), dtype=float)
        for tree in node["trees"]:
            total += _lgbm_tree_values(tree, values)
        return total
    if kind == "xgb":
        values32 = np.asarray(matrix, dtype=np.float32)
        total = np.zeros(len(values32), dtype=float)
        for tree in node["trees"]:
            total += _xgb_tree_values(tree, values32)
        return float(node["baseScore"]) + total
    if kind == "stacking":
        meta_cols = [eval_estimator(sub, matrix) for sub in node["estimators"]]
        meta_x = np.column_stack(meta_cols)
        return eval_estimator(node["final"], meta_x)
    raise ValueError(f"Unknown QAQS estimator kind: {kind!r}")


def predict_quality(model: Mapping[str, Any], matrix: np.ndarray) -> np.ndarray:
    """Raw (unclipped) prediction of one quality model for rows ``matrix`` in feature order."""
    return eval_estimator(model["estimator"], np.asarray(matrix, dtype=float))


def predict_cost(
    model: Mapping[str, Any],
    columns: Mapping[str, np.ndarray],
    chips: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, np.ndarray]:
    """Billed seconds = physical model (per-chip) + gated gradient-boosted residual.

    The residual has no shot input, so it is applied only at shot counts in ``shotsSeen``
    (1,024 in the thesis dataset). Unseen chips fall back to the job-weighted average per-shot
    offset and are flagged in ``unseen_chip``.
    """
    features: List[str] = model["features"]
    phys = model["physical"]
    shots = np.asarray(columns["shots"], dtype=float)
    duration = np.asarray(columns["duration_s"], dtype=float)
    twirl = np.asarray(columns["twirling"], dtype=float)
    n = len(shots)

    per_shot_by_chip: Mapping[str, float] = phys.get("perShotByChip", {})
    fallback = float(phys["perShotFallback"])
    if chips is None:
        a_chip = np.full(n, fallback, dtype=float)
        unseen_chip = np.ones(n, dtype=bool)
    else:
        a_chip = np.empty(n, dtype=float)
        unseen_chip = np.zeros(n, dtype=bool)
        for i, name in enumerate(chips):
            if name is not None and name in per_shot_by_chip:
                a_chip[i] = float(per_shot_by_chip[name])
            else:
                a_chip[i] = fallback
                unseen_chip[i] = True

    dur = np.where(np.isnan(duration), float(phys["durationFillSeconds"]), duration)
    per_shot = (
        a_chip
        + float(phys["durationSlope"]) * dur
        + float(phys["twirlingDurationSlope"]) * dur * twirl
        + float(phys["twirlingPerShotSeconds"]) * twirl
    )
    circuit = shots * per_shot
    physical = (
        float(phys["overheadSeconds"]) + float(phys["twirlingOverheadSeconds"]) * twirl + circuit
    )

    shots_seen = np.asarray(model.get("shotsSeen", [1024]), dtype=float)
    residual_applied = np.isin(shots, shots_seen)
    residual = np.zeros(n, dtype=float)
    if residual_applied.any():
        matrix = np.column_stack([np.asarray(columns[f], dtype=float) for f in features])
        imputed = _impute(matrix, model["preprocessing"]["imputer"])
        raw_res = eval_estimator(model["estimator"], imputed)
        residual = np.where(residual_applied, raw_res, 0.0)

    billed = np.maximum(0.0, physical + residual)
    return {
        "billed_seconds": billed,
        "physical": physical,
        "residual": residual,
        "residual_applied": residual_applied,
        "circuit_seconds": circuit,
        "unseen_chip": unseen_chip,
    }
