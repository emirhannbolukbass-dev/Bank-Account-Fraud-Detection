"""Shared evaluation harness for all FET445 DevTeam58 team members.

Implements:
- 4 common metrics (PR-AUC primary, TPR@5% FPR, ROC-AUC, F1-macro at 5% FPR threshold)
- Leakage-free CV with train & validation scores (mean +/- std) and fit timing
- Validation-fixed 5% FPR threshold applied unchanged to hold-out test set
- Stratified bootstrap 95% confidence intervals on test predictions
- Subgroup fairness (FPR for age < 50 vs age >= 50)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from src.config import AGE_GROUP_THRESHOLD, BOOTSTRAP_N_RESAMPLES, FPR_BUDGET, RANDOM_STATE


def get_positive_scores(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Extract continuous risk scores for the positive class (fraud_bool == 1)."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return np.asarray(proba[:, 1], dtype=np.float64)
        return np.asarray(proba.ravel(), dtype=np.float64)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=np.float64)
    return np.asarray(estimator.predict(X), dtype=np.float64)


def threshold_for_target_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = FPR_BUDGET,
) -> float:
    """Find the lowest score threshold keeping empirical FPR <= target_fpr.

    If scores are constant (e.g. DummyClassifier most_frequent), returns +inf
    so predictions stay at 0 rather than flagging 100% of applicants.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    neg_scores = y_score_arr[y_true_arr == 0]
    if len(neg_scores) == 0 or np.allclose(y_score_arr, y_score_arr[0]):
        return float(np.max(y_score_arr) + 1.0)

    # Exact quantile on negative class scores gives empirical FPR <= target_fpr
    thr = float(np.quantile(neg_scores, 1.0 - target_fpr, method="higher"))
    # Guard against ties at the quantile pushing FPR above target_fpr
    if float(np.mean(neg_scores >= thr)) > target_fpr:
        greater = neg_scores[neg_scores > thr]
        thr = float(np.min(greater)) if len(greater) > 0 else float(np.max(y_score_arr) + 1.0)
    return thr


def tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = FPR_BUDGET,
) -> float:
    """Compute TPR at the operating point where FPR <= target_fpr."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    if np.allclose(y_score_arr, y_score_arr[0]):
        return 0.0
    fpr, tpr, _ = roc_curve(y_true_arr, y_score_arr)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: Optional[float] = None,
    target_fpr: float = FPR_BUDGET,
) -> Dict[str, float]:
    """Compute the 4 common metrics plus realized FPR/TPR at the operating threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    pr_auc = float(average_precision_score(y_true_arr, y_score_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))
    tpr_5 = tpr_at_fpr(y_true_arr, y_score_arr, target_fpr=target_fpr)

    thr = threshold if threshold is not None else threshold_for_target_fpr(y_true_arr, y_score_arr, target_fpr)
    y_pred = (y_score_arr >= thr).astype(int)
    f1_mac = float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0))

    neg_mask = y_true_arr == 0
    pos_mask = y_true_arr == 1
    realized_fpr = float(np.mean(y_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    realized_tpr = float(np.mean(y_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0

    return {
        "pr_auc": pr_auc,
        "tpr_at_5fpr": tpr_5,
        "roc_auc": roc_auc,
        "f1_macro": f1_mac,
        "realized_fpr": realized_fpr,
        "realized_tpr": realized_tpr,
        "threshold": float(thr),
    }


def evaluate_cv_and_test(
    pipeline_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    model_name: str,
    feature_subset_label: str,
    age_test: Optional[pd.Series] = None,
    compute_bootstrap: bool = True,
) -> Dict[str, Any]:
    """Run leakage-free CV (collecting train & val metrics), refit on full train, and test once.

    Decision threshold is fixed strictly from validation folds (5% FPR) and applied
    unchanged to the hold-out test set. Both fixed-threshold realized test metrics
    and test ROC-curve TPR@5% FPR are reported for transparency under temporal shift.
    """
    y_train_arr = y_train.to_numpy(dtype=int)
    y_test_arr = y_test.to_numpy(dtype=int)

    val_fold_metrics: List[Dict[str, float]] = []
    train_fold_metrics: List[Dict[str, float]] = []
    oof_y: List[np.ndarray] = []
    oof_scores: List[np.ndarray] = []
    fold_fit_times: List[float] = []

    for tr_idx, val_idx in cv_splits:
        est = clone(pipeline_factory())
        X_tr, y_tr = X_train.iloc[tr_idx], y_train_arr[tr_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train_arr[val_idx]

        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        fold_fit_times.append(time.perf_counter() - t0)

        tr_scores = get_positive_scores(est, X_tr)
        va_scores = get_positive_scores(est, X_va)

        train_fold_metrics.append(compute_metrics(y_tr, tr_scores))
        val_fold_metrics.append(compute_metrics(y_va, va_scores))
        oof_y.append(y_va)
        oof_scores.append(va_scores)

    # Fix operating threshold on pooled out-of-fold validation predictions (5% FPR)
    oof_y_all = np.concatenate(oof_y)
    oof_scores_all = np.concatenate(oof_scores)
    fixed_threshold = threshold_for_target_fpr(oof_y_all, oof_scores_all, target_fpr=FPR_BUDGET)

    # Refit final model once on full training split and evaluate once on hold-out test
    final_model = clone(pipeline_factory())
    t0 = time.perf_counter()
    final_model.fit(X_train, y_train_arr)
    final_fit_time = time.perf_counter() - t0

    test_scores = get_positive_scores(final_model, X_test)
    test_metrics = compute_metrics(y_test_arr, test_scores, threshold=fixed_threshold)

    # Count final selected features entering the estimator
    n_features = _count_model_features(final_model, X_train.iloc[:5])

    result: Dict[str, Any] = {
        "model": model_name,
        "feature_subset": feature_subset_label,
        "n_features": int(n_features),
        "fit_time_sec": round(float(final_fit_time), 2),
        "cv_mean_fit_time_sec": round(float(np.mean(fold_fit_times)), 2),
        "fixed_val_threshold": float(fixed_threshold),
    }

    for m in ["pr_auc", "tpr_at_5fpr", "roc_auc", "f1_macro"]:
        va_vals = [d[m] for d in val_fold_metrics]
        tr_vals = [d[m] for d in train_fold_metrics]
        result[f"cv_val_{m}_mean"] = float(np.mean(va_vals))
        result[f"cv_val_{m}_std"] = float(np.std(va_vals, ddof=0))
        result[f"cv_train_{m}_mean"] = float(np.mean(tr_vals))
        result[f"cv_train_{m}_std"] = float(np.std(tr_vals, ddof=0))
        result[f"test_{m}"] = float(test_metrics[m])

    result["overfit_gap_pr_auc"] = result["cv_train_pr_auc_mean"] - result["cv_val_pr_auc_mean"]
    result["test_realized_fpr_at_val_thr"] = float(test_metrics["realized_fpr"])
    result["test_realized_tpr_at_val_thr"] = float(test_metrics["realized_tpr"])

    if age_test is not None:
        fairness = compute_age_fairness(y_test_arr, test_scores, age_test.to_numpy(), fixed_threshold)
        result.update(fairness)

    if compute_bootstrap:
        ci = bootstrap_test_ci(y_test_arr, test_scores, fixed_threshold)
        result["bootstrap_ci"] = ci

    return {
        "summary": result,
        "fitted_model": final_model,
        "test_scores": test_scores,
        "val_folds": val_fold_metrics,
        "train_folds": train_fold_metrics,
    }


def _count_model_features(fitted_pipeline: Any, sample_X: pd.DataFrame) -> int:
    """Determine exact number of features entering the final estimator."""
    if hasattr(fitted_pipeline, "named_steps"):
        X_cur = sample_X
        for step_name, step in fitted_pipeline.steps[:-1]:
            X_cur = step.transform(X_cur)
        return int(X_cur.shape[1])
    return int(sample_X.shape[1])


def compute_age_fairness(
    y_true: np.ndarray,
    y_score: np.ndarray,
    age_values: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute subgroup FPR disparity for customer_age >= 50 vs < 50 at fixed threshold."""
    y_pred = (y_score >= threshold).astype(int)
    mask_ge = (age_values >= AGE_GROUP_THRESHOLD) & (y_true == 0)
    mask_lt = (age_values < AGE_GROUP_THRESHOLD) & (y_true == 0)

    fpr_ge = float(np.mean(y_pred[mask_ge] == 1)) if np.any(mask_ge) else 0.0
    fpr_lt = float(np.mean(y_pred[mask_lt] == 1)) if np.any(mask_lt) else 0.0
    fpr_ratio = float(fpr_ge / fpr_lt) if fpr_lt > 0 else float("nan")

    return {
        "test_fpr_age_lt50": fpr_lt,
        "test_fpr_age_ge50": fpr_ge,
        "test_fpr_age_diff": fpr_ge - fpr_lt,
        "test_fpr_age_ratio": fpr_ratio,
    }


def bootstrap_test_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = RANDOM_STATE,
    target_fpr: float = FPR_BUDGET,
) -> Dict[str, Tuple[float, float]]:
    """Exact stratified bootstrap 95% CIs on test predictions (pre-sorted O(N) per resample)."""
    y_true_arr = np.asarray(y_true, dtype=np.int8)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    if np.allclose(y_score_arr, y_score_arr[0]):
        base = compute_metrics(y_true_arr, y_score_arr, threshold=threshold, target_fpr=target_fpr)
        return {
            m: (round(float(base[m]), 4), round(float(base[m]), 4))
            for m in ["pr_auc", "tpr_at_5fpr", "roc_auc", "f1_macro"]
        }

    # Sort descending once; group tie boundaries once
    order = np.argsort(-y_score_arr, kind="mergesort")
    y_s = y_true_arr[order]
    s_s = y_score_arr[order]

    # Indices where distinct score blocks end
    change_idx = np.flatnonzero(np.diff(s_s))
    block_ends = np.append(change_idx, len(s_s) - 1)
    n_blocks = len(block_ends)

    # Map each sorted sample to its distinct-score block id
    block_ids = np.zeros(len(s_s), dtype=np.int32)
    if len(change_idx) > 0:
        block_ids[change_idx + 1] = 1
        np.cumsum(block_ids, out=block_ids)

    pos_blocks = block_ids[y_s == 1]
    neg_blocks = block_ids[y_s == 0]
    n_pos = len(pos_blocks)
    n_neg = len(neg_blocks)
    above_thr_blocks = s_s[block_ends] >= threshold

    rng = np.random.default_rng(seed)
    pr_vals = np.empty(n_resamples, dtype=np.float64)
    roc_vals = np.empty(n_resamples, dtype=np.float64)
    tpr_vals = np.empty(n_resamples, dtype=np.float64)
    f1_vals = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        bp = pos_blocks[rng.integers(0, n_pos, size=n_pos)]
        bn = neg_blocks[rng.integers(0, n_neg, size=n_neg)]
        tp_b = np.bincount(bp, minlength=n_blocks)
        fp_b = np.bincount(bn, minlength=n_blocks)

        tp_cum = np.cumsum(tp_b, dtype=np.float64)
        fp_cum = np.cumsum(fp_b, dtype=np.float64)
        tpr = tp_cum / n_pos
        fpr = fp_cum / n_neg

        # Exact ROC-AUC via trapezoidal rule including (0, 0)
        roc_vals[i] = float(
            np.trapezoid(np.concatenate(([0.0], tpr)), np.concatenate(([0.0], fpr)))
        )

        # Exact PR-AUC (average_precision_score definition)
        denom = tp_cum + fp_cum
        prec = np.divide(tp_cum, denom, out=np.zeros_like(tp_cum), where=denom > 0)
        recall_diff = np.empty_like(tpr)
        recall_diff[0] = tpr[0]
        recall_diff[1:] = tpr[1:] - tpr[:-1]
        pr_vals[i] = float(np.sum(recall_diff * prec))

        # Exact TPR@target_fpr
        valid = np.flatnonzero(fpr <= target_fpr)
        tpr_vals[i] = float(tpr[valid[-1]]) if len(valid) > 0 else 0.0

        # Exact F1-macro at fixed threshold
        tp_t = float(tp_b[above_thr_blocks].sum())
        fp_t = float(fp_b[above_thr_blocks].sum())
        fn_t = n_pos - tp_t
        tn_t = n_neg - fp_t
        f1_pos = (2.0 * tp_t) / (2.0 * tp_t + fp_t + fn_t) if (2.0 * tp_t + fp_t + fn_t) > 0 else 0.0
        f1_neg = (2.0 * tn_t) / (2.0 * tn_t + fn_t + fp_t) if (2.0 * tn_t + fn_t + fp_t) > 0 else 0.0
        f1_vals[i] = 0.5 * (f1_pos + f1_neg)

    def _ci(arr: np.ndarray) -> Tuple[float, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return (round(float(lo), 4), round(float(hi), 4))

    return {
        "pr_auc": _ci(pr_vals),
        "tpr_at_5fpr": _ci(tpr_vals),
        "roc_auc": _ci(roc_vals),
        "f1_macro": _ci(f1_vals),
    }


def format_comparison_table(summaries: List[Dict[str, Any]]) -> pd.DataFrame:
    """Format the Section 6 end-of-notebook summary table with CV mean +/- std, test scores, and fit time."""
    rows = []
    for s in summaries:
        rows.append(
            {
                "Model": s["model"],
                "Öznitelik Alt Kümesi": f"{s['feature_subset']} ({s['n_features']})",
                "PR-AUC (ÇD ort ± ss)": f"{s['cv_val_pr_auc_mean']:.4f} ± {s['cv_val_pr_auc_std']:.4f}",
                "TPR@%5 FPR (ÇD ort ± ss)": f"{s['cv_val_tpr_at_5fpr_mean']:.4f} ± {s['cv_val_tpr_at_5fpr_std']:.4f}",
                "ROC-AUC (ÇD ort ± ss)": f"{s['cv_val_roc_auc_mean']:.4f} ± {s['cv_val_roc_auc_std']:.4f}",
                "F1-Makro (ÇD ort ± ss)": f"{s['cv_val_f1_macro_mean']:.4f} ± {s['cv_val_f1_macro_std']:.4f}",
                "Eğitim PR-AUC (ÇD)": f"{s['cv_train_pr_auc_mean']:.4f}",
                "Test PR-AUC": round(s["test_pr_auc"], 4),
                "Test TPR@%5 FPR": round(s["test_tpr_at_5fpr"], 4),
                "Test ROC-AUC": round(s["test_roc_auc"], 4),
                "Test F1-Makro": round(s["test_f1_macro"], 4),
                "Eğitim Süresi (sn)": s["fit_time_sec"],
            }
        )
    return pd.DataFrame(rows)
