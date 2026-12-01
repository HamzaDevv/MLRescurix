"""Pure prediction-space ensembling, calibration, and OOF residual orthogonality math."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

LOWER_IS_BETTER_METRICS = frozenset(
    {"log_loss", "logloss", "bce", "multiclass_log_loss", "mlogloss", "cross_entropy", "rmse", "mae", "rmsle", "smape"}
)


def metric_higher_is_better(metric: str) -> bool:
    return metric.strip().lower() not in LOWER_IS_BETTER_METRICS


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    *,
    higher_is_better: Optional[bool] = None,
    custom_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    threshold: float = 0.5,
) -> float:
    """Compute prediction-space metric for inner ensemble optimization (not authoritative)."""
    if custom_fn is not None:
        return float(custom_fn(y_true, y_pred))

    m = metric.strip().lower()
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if m in ("rmse",):
        return float(np.sqrt(mean_squared_error(yt.astype(float), yp.astype(float))))
    if m in ("mae",):
        return float(mean_absolute_error(yt.astype(float), yp.astype(float)))
    if m in ("rmsle",):
        yt_c = np.clip(yt.astype(float), 0.0, None)
        yp_c = np.clip(yp.astype(float), 0.0, None)
        return float(np.sqrt(np.mean((np.log1p(yp_c) - np.log1p(yt_c)) ** 2)))
    if m in ("smape",):
        yt_f = yt.astype(float)
        yp_f = yp.astype(float)
        denom = np.abs(yt_f) + np.abs(yp_f)
        terms = np.where(denom == 0.0, 0.0, 2.0 * np.abs(yp_f - yt_f) / denom)
        return float(100.0 * np.mean(terms))
    if m in ("r2", "r2_score"):
        return float(r2_score(yt.astype(float), yp.astype(float)))
    if m in ("spearman", "spearmanr"):
        corr = spearmanr(yt.astype(float), yp.astype(float)).statistic
        return float(0.0 if np.isnan(corr) else corr)
    if m in ("roc_auc", "auc"):
        if yp.ndim == 2 and yp.shape[1] > 2:
            return float(roc_auc_score(yt, yp, multi_class="ovr"))
        p = yp[:, 1] if (yp.ndim == 2 and yp.shape[1] == 2) else yp
        return float(roc_auc_score(yt, p))
    if m in ("pr_auc", "average_precision", "ap"):
        p = yp[:, 1] if (yp.ndim == 2 and yp.shape[1] == 2) else yp
        return float(average_precision_score(yt, p))
    if m in ("log_loss", "logloss", "bce"):
        p = np.clip(yp.astype(float), 1e-15, 1.0 - 1e-15)
        return float(log_loss(yt, p, labels=[0, 1] if p.ndim == 1 else None))
    if m in ("multiclass_log_loss", "mlogloss", "cross_entropy"):
        p = np.clip(yp.astype(float), 1e-15, 1.0 - 1e-15)
        p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
        return float(log_loss(yt, p))
    if m in ("accuracy", "acc"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else (yp >= threshold).astype(int)
        return float(accuracy_score(yt, cls_pred))
    if m in ("balanced_accuracy", "balanced_acc"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else (yp >= threshold).astype(int)
        return float(balanced_accuracy_score(yt, cls_pred))
    if m in ("f1", "f1_binary"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else (yp >= threshold).astype(int)
        return float(f1_score(yt, cls_pred, zero_division=0))
    if m in ("f1_macro", "macro_f1"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else (yp >= threshold).astype(int)
        return float(f1_score(yt, cls_pred, average="macro", zero_division=0))
    if m in ("mcc", "matthews_corrcoef"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else (yp >= threshold).astype(int)
        return float(matthews_corrcoef(yt, cls_pred))
    if m in ("qwk", "cohen_kappa_quadratic"):
        cls_pred = np.argmax(yp, axis=1) if yp.ndim == 2 else np.rint(yp).astype(int)
        return float(cohen_kappa_score(yt.astype(int), cls_pred, weights="quadratic"))
    raise ValueError(f"Unsupported metric '{metric}' in ensemble_math.score_predictions")


def _normalize_weights(weights: Sequence[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0.0, None)
    s = float(w.sum())
    if s <= 0.0:
        return np.full(len(w), 1.0 / max(1, len(w)), dtype=float)
    return w / s


def _stack_predictions(predictions_list: Sequence[np.ndarray]) -> np.ndarray:
    if not predictions_list:
        raise ValueError("predictions_list must not be empty")
    arrays = [np.asarray(p, dtype=float) for p in predictions_list]
    base_shape = arrays[0].shape
    for i, a in enumerate(arrays):
        if a.shape != base_shape:
            raise ValueError(f"Prediction array {i} shape {a.shape} != expected {base_shape}")
    return np.stack(arrays, axis=0)  # (M, N) or (M, N, C)


def weighted_blend(predictions_list: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    stacked = _stack_predictions(predictions_list)
    w = _normalize_weights(weights)
    if stacked.ndim == 2:
        return np.tensordot(w, stacked, axes=(0, 0))
    return np.tensordot(w, stacked, axes=(0, 0))


def rank_average(
    predictions_list: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
    *,
    row_normalize_multiclass: bool = True,
) -> np.ndarray:
    """Rank-normalize each model's predictions to [0, 1] and compute weighted average."""
    stacked = _stack_predictions(predictions_list)
    m, n = stacked.shape[0], stacked.shape[1]
    w = _normalize_weights(weights if weights is not None else np.ones(m, dtype=float))

    if stacked.ndim == 2:
        ranked = np.zeros_like(stacked, dtype=float)
        for i in range(m):
            ranked[i] = rankdata(stacked[i], method="average") / max(1, n)
        return np.tensordot(w, ranked, axes=(0, 0))

    ranked = np.zeros_like(stacked, dtype=float)
    for i in range(m):
        for c in range(stacked.shape[2]):
            ranked[i, :, c] = rankdata(stacked[i, :, c], method="average") / max(1, n)
    blended = np.tensordot(w, ranked, axes=(0, 0))
    if row_normalize_multiclass:
        denom = np.clip(blended.sum(axis=1, keepdims=True), 1e-12, None)
        blended = blended / denom
    return blended


@dataclass
class BlendResult:
    weights: np.ndarray
    blended_oof: np.ndarray
    score: float
    metric: str
    higher_is_better: bool
    history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class NestedBlendResult:
    nested_oof: np.ndarray
    fold_weights: List[np.ndarray]
    mean_weights: np.ndarray
    nested_cv_score: float
    metric: str
    higher_is_better: bool
    method: str
    holdout_pred: Optional[np.ndarray] = None


@dataclass
class CalibrationResult:
    calibrated_oof: np.ndarray
    calibrated_holdout: Optional[np.ndarray]
    method: str
    raw_log_loss: float
    calibrated_log_loss: float


@dataclass
class ThresholdResult:
    best_threshold: float
    nested_cv_score: float
    full_oof_score: float
    metric: str
    fold_thresholds: List[float] = field(default_factory=list)


def _is_better(new_score: float, best_score: float, hib: bool) -> bool:
    return new_score > best_score if hib else new_score < best_score


def caruana_hill_climbing(
    oof_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    metric: str,
    *,
    max_iters: int = 50,
    allow_replacement: bool = True,
    init_top_k: int = 1,
    higher_is_better: Optional[bool] = None,
    custom_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> BlendResult:
    """Caruana greedy ensemble selection with optional replacement."""
    stacked = _stack_predictions(oof_list)
    m = stacked.shape[0]
    yt = np.asarray(y_true)
    hib = metric_higher_is_better(metric) if higher_is_better is None else bool(higher_is_better)

    indiv_scores = [
        score_predictions(yt, stacked[i], metric, higher_is_better=hib, custom_fn=custom_fn)
        for i in range(m)
    ]
    ranked_idx = sorted(range(m), key=lambda i: indiv_scores[i], reverse=hib)

    counts = np.zeros(m, dtype=float)
    init_n = max(1, min(int(init_top_k), m))
    for idx in ranked_idx[:init_n]:
        counts[idx] += 1.0

    cur_blend = weighted_blend(oof_list, counts)
    best_score = score_predictions(yt, cur_blend, metric, higher_is_better=hib, custom_fn=custom_fn)
    history: List[Dict[str, Any]] = [
        {"iter": 0, "added_model": ranked_idx[:init_n], "score": best_score}
    ]

    for step in range(1, max(1, int(max_iters))):
        best_cand_idx: Optional[int] = None
        best_cand_score = best_score
        for i in range(m):
            if not allow_replacement and counts[i] > 0:
                continue
            trial_counts = counts.copy()
            trial_counts[i] += 1.0
            trial_pred = weighted_blend(oof_list, trial_counts)
            trial_score = score_predictions(yt, trial_pred, metric, higher_is_better=hib, custom_fn=custom_fn)
            if _is_better(trial_score, best_cand_score, hib):
                best_cand_score = trial_score
                best_cand_idx = i
        if best_cand_idx is None:
            break
        counts[best_cand_idx] += 1.0
        best_score = best_cand_score
        history.append({"iter": step, "added_model": best_cand_idx, "score": best_score})

    weights = _normalize_weights(counts)
    blended = weighted_blend(oof_list, weights)
    final_score = score_predictions(yt, blended, metric, higher_is_better=hib, custom_fn=custom_fn)
    return BlendResult(
        weights=weights,
        blended_oof=blended,
        score=final_score,
        metric=metric,
        higher_is_better=hib,
        history=history,
    )


def optimize_blend_weights(
    oof_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    metric: str,
    *,
    method: str = "slsqp",
    higher_is_better: Optional[bool] = None,
    custom_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    initial_weights: Optional[Sequence[float]] = None,
) -> BlendResult:
    """Metric-direct convex simplex blend optimization via SLSQP or Nelder-Mead."""
    stacked = _stack_predictions(oof_list)
    m = stacked.shape[0]
    yt = np.asarray(y_true)
    hib = metric_higher_is_better(metric) if higher_is_better is None else bool(higher_is_better)

    w0 = _normalize_weights(initial_weights if initial_weights is not None else np.ones(m, dtype=float))
    meth = method.strip().lower()

    if m == 1:
        s0 = score_predictions(yt, stacked[0], metric, higher_is_better=hib, custom_fn=custom_fn)
        return BlendResult(
            weights=np.array([1.0], dtype=float),
            blended_oof=stacked[0].copy(),
            score=s0,
            metric=metric,
            higher_is_better=hib,
        )

    if meth == "slsqp":
        def obj_slsqp(w: np.ndarray) -> float:
            wn = _normalize_weights(w)
            pred = np.tensordot(wn, stacked, axes=(0, 0))
            sc = score_predictions(yt, pred, metric, higher_is_better=hib, custom_fn=custom_fn)
            return -sc if hib else sc

        res = minimize(
            obj_slsqp,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 200, "ftol": 1e-9},
        )
        weights = _normalize_weights(res.x)
    elif meth in ("nelder_mead", "nelder-mead"):
        z0 = np.log(np.clip(w0, 1e-6, None))

        def obj_nm(z: np.ndarray) -> float:
            wn = softmax(z)
            pred = np.tensordot(wn, stacked, axes=(0, 0))
            sc = score_predictions(yt, pred, metric, higher_is_better=hib, custom_fn=custom_fn)
            return -sc if hib else sc

        res = minimize(obj_nm, z0, method="Nelder-Mead", options={"maxiter": 300})
        weights = _normalize_weights(softmax(res.x))
    else:
        raise ValueError(f"Unsupported blend optimization method '{method}' (use 'slsqp' or 'nelder_mead')")

    blended = weighted_blend(oof_list, weights)
    final_score = score_predictions(yt, blended, metric, higher_is_better=hib, custom_fn=custom_fn)
    return BlendResult(
        weights=weights,
        blended_oof=blended,
        score=final_score,
        metric=metric,
        higher_is_better=hib,
    )


def nested_cv_blend(
    oof_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    folds: Sequence[int] | np.ndarray,
    metric: str,
    *,
    method: str = "caruana",
    higher_is_better: Optional[bool] = None,
    custom_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    holdout_list: Optional[Sequence[np.ndarray]] = None,
    **method_kwargs: Any,
) -> NestedBlendResult:
    """Leak-free nested CV ensembling: fit weights on `folds != f`, predict on `folds == f`."""
    stacked = _stack_predictions(oof_list)
    m, n = stacked.shape[0], stacked.shape[1]
    yt = np.asarray(y_true)
    fold_arr = np.asarray(folds)
    if len(yt) != n or len(fold_arr) != n:
        raise ValueError("y_true and folds length must match OOF predictions")

    hib = metric_higher_is_better(metric) if higher_is_better is None else bool(higher_is_better)
    unique_folds = sorted(int(f) for f in np.unique(fold_arr))
    if len(unique_folds) < 2:
        raise ValueError("nested_cv_blend requires at least 2 distinct CV folds")

    nested_oof = np.zeros_like(stacked[0], dtype=float)
    fold_weights: List[np.ndarray] = []
    meth = method.strip().lower()

    for f in unique_folds:
        tr_mask = fold_arr != f
        va_mask = fold_arr == f
        tr_oofs = [stacked[i, tr_mask] for i in range(m)]
        va_oofs = [stacked[i, va_mask] for i in range(m)]
        tr_y = yt[tr_mask]

        if meth == "caruana":
            res = caruana_hill_climbing(
                tr_oofs, tr_y, metric, higher_is_better=hib, custom_fn=custom_fn, **method_kwargs
            )
            w = res.weights
            nested_oof[va_mask] = weighted_blend(va_oofs, w)
        elif meth in ("slsqp", "nelder_mead", "nelder-mead"):
            res = optimize_blend_weights(
                tr_oofs, tr_y, metric, method=meth, higher_is_better=hib, custom_fn=custom_fn, **method_kwargs
            )
            w = res.weights
            nested_oof[va_mask] = weighted_blend(va_oofs, w)
        elif meth == "rank_average":
            w = np.full(m, 1.0 / m, dtype=float)
            nested_oof[va_mask] = rank_average(va_oofs, w)
        elif meth == "equal":
            w = np.full(m, 1.0 / m, dtype=float)
            nested_oof[va_mask] = weighted_blend(va_oofs, w)
        else:
            raise ValueError(f"Unsupported nested_cv_blend method: {method}")

        fold_weights.append(w)

    mean_weights = _normalize_weights(np.mean(np.stack(fold_weights, axis=0), axis=0))
    nested_score = score_predictions(yt, nested_oof, metric, higher_is_better=hib, custom_fn=custom_fn)

    holdout_pred: Optional[np.ndarray] = None
    if holdout_list is not None:
        if meth == "rank_average":
            holdout_pred = rank_average(holdout_list, mean_weights)
        else:
            holdout_pred = weighted_blend(holdout_list, mean_weights)

    return NestedBlendResult(
        nested_oof=nested_oof,
        fold_weights=fold_weights,
        mean_weights=mean_weights,
        nested_cv_score=nested_score,
        metric=metric,
        higher_is_better=hib,
        method=meth,
        holdout_pred=holdout_pred,
    )


def _fit_transform_calibrator(
    tr_probs: np.ndarray,
    tr_y: np.ndarray,
    va_probs: np.ndarray,
    method: str,
) -> Tuple[np.ndarray, Any]:
    meth = method.strip().lower()
    if tr_probs.ndim == 2 and tr_probs.shape[1] > 1:
        p_tr = np.clip(tr_probs, 1e-12, 1.0 - 1e-12)
        p_va = np.clip(va_probs, 1e-12, 1.0 - 1e-12)
        logits_tr = np.log(p_tr)
        logits_va = np.log(p_va)

        def temp_loss(temp: float) -> float:
            scaled = softmax(logits_tr / max(0.05, temp), axis=1)
            return float(log_loss(tr_y, np.clip(scaled, 1e-15, 1.0 - 1e-15)))

        opt = minimize_scalar(temp_loss, bounds=(0.1, 10.0), method="bounded")
        t_opt = float(opt.x)
        cal_va = softmax(logits_va / max(0.05, t_opt), axis=1)
        return cal_va, t_opt

    p_tr = np.clip(tr_probs.astype(float), 1e-12, 1.0 - 1e-12)
    p_va = np.clip(va_probs.astype(float), 1e-12, 1.0 - 1e-12)
    if meth == "platt":
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        logits_tr = np.log(p_tr / (1.0 - p_tr)).reshape(-1, 1)
        logits_va = np.log(p_va / (1.0 - p_va)).reshape(-1, 1)
        lr.fit(logits_tr, tr_y.astype(int))
        return lr.predict_proba(logits_va)[:, 1], lr
    if meth == "isotonic":
        iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        iso.fit(p_tr, tr_y.astype(float))
        return iso.predict(p_va), iso
    if meth == "temperature":
        logits_tr = np.log(p_tr / (1.0 - p_tr))
        logits_va = np.log(p_va / (1.0 - p_va))

        def bin_temp_loss(temp: float) -> float:
            prob = 1.0 / (1.0 + np.exp(-logits_tr / max(0.05, temp)))
            return float(log_loss(tr_y.astype(int), np.clip(prob, 1e-15, 1.0 - 1e-15)))

        opt = minimize_scalar(bin_temp_loss, bounds=(0.1, 10.0), method="bounded")
        t_opt = float(opt.x)
        cal_va = 1.0 / (1.0 + np.exp(-logits_va / max(0.05, t_opt)))
        return cal_va, t_opt
    raise ValueError(f"Unsupported calibration method '{method}'")


def _safe_log_loss(yt: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=float), 1e-15, 1.0 - 1e-15)
    if p.ndim == 2 and p.shape[1] > 1:
        p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
        return float(log_loss(yt, p))
    return float(log_loss(yt, p, labels=[0, 1]))


def calibrate_probabilities(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    method: str = "platt",
    folds: Optional[Sequence[int] | np.ndarray] = None,
    holdout_probs: Optional[np.ndarray] = None,
) -> CalibrationResult:
    """Calibrate binary or multiclass probabilities, leak-free across CV folds when `folds` is given."""
    probs = np.asarray(oof_probs, dtype=float)
    yt = np.asarray(y_true)
    raw_ll = _safe_log_loss(yt, probs)

    if folds is not None:
        fold_arr = np.asarray(folds)
        cal_oof = np.zeros_like(probs, dtype=float)
        holdout_parts: List[np.ndarray] = []
        for f in sorted(int(x) for x in np.unique(fold_arr)):
            tr_mask = fold_arr != f
            va_mask = fold_arr == f
            cal_va, _ = _fit_transform_calibrator(probs[tr_mask], yt[tr_mask], probs[va_mask], method)
            cal_oof[va_mask] = cal_va
            if holdout_probs is not None:
                cal_h, _ = _fit_transform_calibrator(
                    probs[tr_mask], yt[tr_mask], np.asarray(holdout_probs, dtype=float), method
                )
                holdout_parts.append(cal_h)
        cal_holdout = np.mean(np.stack(holdout_parts, axis=0), axis=0) if holdout_parts else None
    else:
        cal_oof, _ = _fit_transform_calibrator(probs, yt, probs, method)
        cal_holdout = (
            _fit_transform_calibrator(probs, yt, np.asarray(holdout_probs, dtype=float), method)[0]
            if holdout_probs is not None
            else None
        )

    cal_ll = _safe_log_loss(yt, cal_oof)
    return CalibrationResult(
        calibrated_oof=cal_oof,
        calibrated_holdout=cal_holdout,
        method=method,
        raw_log_loss=raw_ll,
        calibrated_log_loss=cal_ll,
    )


def optimize_binary_threshold(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    metric: str = "f1",
    folds: Optional[Sequence[int] | np.ndarray] = None,
    grid_steps: int = 199,
) -> ThresholdResult:
    """Find optimal binary decision threshold (with leak-free nested fold evaluation when `folds` provided)."""
    probs = np.asarray(oof_probs, dtype=float)
    yt = np.asarray(y_true, dtype=int)
    grid = np.linspace(0.01, 0.99, max(19, int(grid_steps)))
    hib = metric_higher_is_better(metric)

    def best_on_slice(p_slice: np.ndarray, y_slice: np.ndarray) -> float:
        best_t = 0.5
        best_sc = -float("inf") if hib else float("inf")
        for t in grid:
            sc = score_predictions(y_slice, p_slice, metric, higher_is_better=hib, threshold=float(t))
            if _is_better(sc, best_sc, hib):
                best_sc = sc
                best_t = float(t)
        return best_t

    full_t = best_on_slice(probs, yt)
    full_score = score_predictions(yt, probs, metric, higher_is_better=hib, threshold=full_t)

    if folds is None:
        return ThresholdResult(
            best_threshold=full_t,
            nested_cv_score=full_score,
            full_oof_score=full_score,
            metric=metric,
            fold_thresholds=[full_t],
        )

    fold_arr = np.asarray(folds)
    oof_binary = np.zeros(len(probs), dtype=int)
    fold_ts: List[float] = []
    for f in sorted(int(x) for x in np.unique(fold_arr)):
        tr_mask = fold_arr != f
        va_mask = fold_arr == f
        t_f = best_on_slice(probs[tr_mask], yt[tr_mask])
        fold_ts.append(t_f)
        oof_binary[va_mask] = (probs[va_mask] >= t_f).astype(int)

    nested_sc = score_predictions(yt, oof_binary.astype(float), metric, higher_is_better=hib, threshold=0.5)
    return ThresholdResult(
        best_threshold=float(np.median(fold_ts)),
        nested_cv_score=nested_sc,
        full_oof_score=full_score,
        metric=metric,
        fold_thresholds=fold_ts,
    )


def compute_oof_orthogonality(
    oof_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    *,
    task_type: str = "auto",
) -> Dict[str, Any]:
    """Compute pairwise OOF residual correlation & diversity scores for Apex QD selection."""
    if len(oof_dict) < 1:
        raise ValueError("oof_dict must contain at least 1 candidate")
    names = list(oof_dict.keys())
    arrays = [np.asarray(oof_dict[k], dtype=float) for k in names]
    yt = np.asarray(y_true)

    first = arrays[0]
    if task_type == "auto":
        if first.ndim == 2 and first.shape[1] > 1:
            resolved_task = "multiclass"
        elif set(np.unique(yt)).issubset({0, 1, 0.0, 1.0}) and np.all((first >= 0.0) & (first <= 1.0)):
            resolved_task = "binary"
        else:
            resolved_task = "regression"
    else:
        resolved_task = task_type.lower()

    residuals: Dict[str, np.ndarray] = {}
    flat_preds: Dict[str, np.ndarray] = {}
    discrete_preds: Dict[str, np.ndarray] = {}

    if resolved_task == "multiclass":
        n_cls = first.shape[1]
        yt_int = yt.astype(int)
        onehot = np.eye(n_cls, dtype=float)[yt_int]
        for name, arr in zip(names, arrays):
            residuals[name] = (arr - onehot).ravel()
            flat_preds[name] = arr.ravel()
            discrete_preds[name] = np.argmax(arr, axis=1)
    elif resolved_task == "binary":
        yt_f = yt.astype(float)
        for name, arr in zip(names, arrays):
            p = arr[:, 1] if (arr.ndim == 2 and arr.shape[1] == 2) else arr.ravel()
            residuals[name] = p - yt_f
            flat_preds[name] = p
            discrete_preds[name] = (p >= 0.5).astype(int)
    else:
        yt_f = yt.astype(float)
        for name, arr in zip(names, arrays):
            p = arr.ravel()
            residuals[name] = p - yt_f
            flat_preds[name] = p

    def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 1.0 if np.allclose(a, b) else 0.0
        c = float(np.corrcoef(a, b)[0, 1])
        return 0.0 if np.isnan(c) else c

    def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 1.0 if np.allclose(a, b) else 0.0
        c = float(spearmanr(a, b).statistic)
        return 0.0 if np.isnan(c) else c

    res_pearson: Dict[str, Dict[str, float]] = {n: {} for n in names}
    res_spearman: Dict[str, Dict[str, float]] = {n: {} for n in names}
    pred_pearson: Dict[str, Dict[str, float]] = {n: {} for n in names}
    disagreement: Dict[str, Dict[str, float]] = {n: {} for n in names} if discrete_preds else {}
    pairs: List[Dict[str, Any]] = []

    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            rp = 1.0 if i == j else _safe_pearson(residuals[ni], residuals[nj])
            rs = 1.0 if i == j else _safe_spearman(residuals[ni], residuals[nj])
            pp = 1.0 if i == j else _safe_pearson(flat_preds[ni], flat_preds[nj])
            res_pearson[ni][nj] = round(rp, 6)
            res_spearman[ni][nj] = round(rs, 6)
            pred_pearson[ni][nj] = round(pp, 6)
            if discrete_preds:
                dis = 0.0 if i == j else float(np.mean(discrete_preds[ni] != discrete_preds[nj]))
                disagreement[ni][nj] = round(dis, 6)
            if j > i:
                pairs.append(
                    {
                        "pair": [ni, nj],
                        "residual_pearson": round(rp, 6),
                        "residual_spearman": round(rs, 6),
                        "prediction_pearson": round(pp, 6),
                        "orthogonality": round(1.0 - abs(rp), 6),
                    }
                )

    candidate_diversity: Dict[str, Dict[str, float]] = {}
    for ni in names:
        others = [abs(res_pearson[ni][nj]) for nj in names if nj != ni]
        mean_abs_corr = float(np.mean(others)) if others else 0.0
        candidate_diversity[ni] = {
            "mean_abs_residual_corr": round(mean_abs_corr, 6),
            "orthogonality_score": round(max(0.0, 1.0 - mean_abs_corr), 6),
        }

    pairs.sort(key=lambda p: p["orthogonality"], reverse=True)
    return {
        "task_type": resolved_task,
        "candidates": names,
        "residual_pearson": res_pearson,
        "residual_spearman": res_spearman,
        "prediction_pearson": pred_pearson,
        "disagreement_rate": disagreement,
        "candidate_diversity": candidate_diversity,
        "most_orthogonal_pairs": pairs,
    }
