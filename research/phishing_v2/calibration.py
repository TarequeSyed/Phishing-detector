"""Post-hoc probability calibration and reliability evaluation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

CALIBRATION_METHODS: tuple[str, ...] = (
    "uncalibrated",
    "temperature",
    "sigmoid",
    "isotonic",
)


def build_calibrator(
    method: str,
    base_pipeline: Pipeline,
) -> FrozenEstimator | CalibratedClassifierCV:
    """Construct a frozen-base estimator or post-hoc calibrator for `method`."""
    if method == "uncalibrated":
        return FrozenEstimator(base_pipeline)
    if method in ("temperature", "sigmoid", "isotonic"):
        # cv=2 satisfies scikit-learn's internal prediction pass over FrozenEstimator
        # without refitting the frozen Phase 1 pipeline.
        return CalibratedClassifierCV(
            estimator=FrozenEstimator(base_pipeline),
            method=method,
            cv=2,
        )
    raise ValueError(
        f"Unsupported calibration method {method!r}. Expected one of {CALIBRATION_METHODS}."
    )


def compute_calibration_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute proper scoring rules, discrimination metrics, ECE/MCE, and bin stats."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins: list[dict[str, Any]] = []
    n_total = len(y_arr)

    for idx in range(n_bins):
        lower = float(bin_edges[idx])
        upper = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p_arr >= lower) & (p_arr <= upper)
        else:
            mask = (p_arr >= lower) & (p_arr < upper)

        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_index": idx,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "mean_pred_prob": None,
                    "empirical_pos_rate": None,
                    "abs_gap": None,
                }
            )
            continue

        mean_pred = float(p_arr[mask].mean())
        emp_rate = float(y_arr[mask].mean())
        gap = abs(emp_rate - mean_pred)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin_index": idx,
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_pred_prob": mean_pred,
                "empirical_pos_rate": emp_rate,
                "abs_gap": float(gap),
            }
        )

    return {
        "n_samples": int(n_total),
        "log_loss": float(log_loss(y_arr, p_arr, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "pr_auc": float(average_precision_score(y_arr, p_arr)),
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": int(n_bins),
        "bins": bins,
    }


def evaluate_calibrators_cv(
    base_pipeline: Pipeline,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    groups_cal: pd.Series,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
    n_splits: int = 5,
    random_state: int = 42,
    n_bins: int = 10,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Compare calibration methods using domain-grouped out-of-fold CV on calibration data."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    folds = list(splitter.split(X_cal, y_cal, groups_cal))
    oof_probs: dict[str, np.ndarray] = {
        method: np.zeros(len(y_cal), dtype=float) for method in methods
    }

    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        tr_domains = set(groups_cal.iloc[tr_idx].tolist())
        val_domains = set(groups_cal.iloc[val_idx].tolist())
        overlap = len(tr_domains & val_domains)
        if overlap != 0:
            raise AssertionError(
                f"Calibration CV fold {fold_idx} has domain overlap: {overlap}"
            )

        X_tr, y_tr = X_cal.iloc[tr_idx], y_cal.iloc[tr_idx].to_numpy(dtype=int)
        X_val = X_cal.iloc[val_idx]

        for method in methods:
            calibrator = build_calibrator(method, base_pipeline)
            calibrator.fit(X_tr, y_tr)
            oof_probs[method][val_idx] = calibrator.predict_proba(X_val)[:, 1]

    y_arr = y_cal.to_numpy(dtype=int)
    cv_results = {
        method: compute_calibration_metrics(y_arr, oof_probs[method], n_bins=n_bins)
        for method in methods
    }
    return cv_results, oof_probs


def select_best_method(cv_results: dict[str, dict[str, Any]]) -> str:
    """Select the calibration method minimizing out-of-fold log-loss, Brier score, then ECE."""
    if not cv_results:
        raise ValueError("cv_results must not be empty.")
    return min(
        cv_results.keys(),
        key=lambda m: (
            cv_results[m]["log_loss"],
            cv_results[m]["brier_score"],
            cv_results[m]["ece"],
        ),
    )


def extract_calibrator_params(method: str, estimator: Any) -> dict[str, Any]:
    """Extract human-readable parameters from a fitted Phase 2 calibrator."""
    if method == "uncalibrated":
        return {}

    cal_obj = estimator.calibrated_classifiers_[0].calibrators[0]
    if method == "temperature":
        beta = float(cal_obj.beta_)
        # For binary 1D decision_function outputs x, sklearn converts x to (-x, x)
        # and computes softmax(beta * (-x, x)), which equals sigmoid(2 * beta * x).
        eff_scale = 2.0 * beta
        return {
            "beta": beta,
            "effective_binary_logit_scale": eff_scale,
            "effective_binary_temperature": float(1.0 / eff_scale) if eff_scale != 0.0 else None,
        }
    if method == "sigmoid":
        return {"a": float(cal_obj.a_), "b": float(cal_obj.b_)}
    if method == "isotonic":
        return {
            "increasing": bool(cal_obj.increasing_),
            "x_min": float(cal_obj.X_min_),
            "x_max": float(cal_obj.X_max_),
            "n_thresholds": int(len(cal_obj.X_thresholds_)),
        }
    return {}


def format_calibration_comparison(cv_results: dict[str, dict[str, Any]]) -> str:
    """Format an aligned summary table of candidate calibration CV metrics."""
    lines = [
        "=== Phase 2 Domain-Grouped Calibration CV Comparison ===",
        (
            f"{'method':14s} {'log_loss':>10s} {'brier':>10s} "
            f"{'ece':>10s} {'mce':>10s} {'roc_auc':>10s} {'pr_auc':>10s}"
        ),
    ]
    for method, m in cv_results.items():
        lines.append(
            f"{method:14s} {m['log_loss']:10.6f} {m['brier_score']:10.6f} "
            f"{m['ece']:10.6f} {m['mce']:10.6f} {m['roc_auc']:10.6f} {m['pr_auc']:10.6f}"
        )
    return "\n".join(lines)


def format_reliability_bins(bins: list[dict[str, Any]], title: str) -> str:
    """Format reliability diagram bin statistics."""
    lines = [
        f"=== {title} ===",
        f"{'bin':>7s} {'count':>8s} {'mean_pred':>11s} {'emp_rate':>11s} {'abs_gap':>10s}",
    ]
    for b in bins:
        rng = f"[{b['lower']:.1f},{b['upper']:.1f}]"
        if b["count"] == 0:
            lines.append(f"{rng:>7s} {0:8d} {'-':>11s} {'-':>11s} {'-':>10s}")
        else:
            lines.append(
                f"{rng:>7s} {b['count']:8d} {b['mean_pred_prob']:11.6f} "
                f"{b['empirical_pos_rate']:11.6f} {b['abs_gap']:10.6f}"
            )
    return "\n".join(lines)
