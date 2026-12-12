"""Phase 3: Final one-shot evaluation on the held-out test split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .calibration import compute_calibration_metrics, format_reliability_bins
from .dataset import load_phiusiil_dataset
from .phase1 import DEFAULT_ARTIFACT_DIR as DEFAULT_PHASE1_ARTIFACT_DIR
from .phase1 import DEFAULT_DATA_PATH, RESEARCH_DIR
from .phase2 import DEFAULT_PHASE2_ARTIFACT_DIR

DEFAULT_PHASE3_ARTIFACT_DIR = RESEARCH_DIR / "artifacts" / "phase3"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute thresholded binary classification metrics and confusion counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def format_test_comparison(
    uncal_metrics: dict[str, Any],
    cal_metrics: dict[str, Any],
    selected_method: str,
) -> str:
    """Format an aligned comparison table for uncalibrated vs calibrated test metrics."""
    lines = [
        "=== Phase 3 Held-Out Test Comparison ===",
        (
            f"{'model':22s} {'log_loss':>10s} {'brier':>10s} "
            f"{'ece':>10s} {'mce':>10s} {'roc_auc':>10s} {'pr_auc':>10s}"
        ),
    ]
    rows = [
        ("uncalibrated (Phase 1)", uncal_metrics),
        (f"{selected_method} (Phase 2)", cal_metrics),
    ]
    for label, m in rows:
        lines.append(
            f"{label:22s} {m['log_loss']:10.6f} {m['brier_score']:10.6f} "
            f"{m['ece']:10.6f} {m['mce']:10.6f} {m['roc_auc']:10.6f} {m['pr_auc']:10.6f}"
        )

    lines.append("-" * 86)
    lines.append(
        f"{'delta (cal - uncal)':22s} "
        f"{cal_metrics['log_loss'] - uncal_metrics['log_loss']:+10.6f} "
        f"{cal_metrics['brier_score'] - uncal_metrics['brier_score']:+10.6f} "
        f"{cal_metrics['ece'] - uncal_metrics['ece']:+10.6f} "
        f"{cal_metrics['mce'] - uncal_metrics['mce']:+10.6f} "
        f"{cal_metrics['roc_auc'] - uncal_metrics['roc_auc']:+10.6f} "
        f"{cal_metrics['pr_auc'] - uncal_metrics['pr_auc']:+10.6f}"
    )
    return "\n".join(lines)


def run_phase3(
    csv_path: Path = DEFAULT_DATA_PATH,
    phase1_artifact_dir: Path = DEFAULT_PHASE1_ARTIFACT_DIR,
    phase2_artifact_dir: Path = DEFAULT_PHASE2_ARTIFACT_DIR,
    artifact_dir: Path = DEFAULT_PHASE3_ARTIFACT_DIR,
    n_bins: int = 10,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Perform the final evaluation on the locked held-out test split."""
    splits_path = phase1_artifact_dir / "split_indices.npz"
    cal_model_path = phase2_artifact_dir / "calibrated_model_phase2.joblib"
    if not splits_path.exists():
        raise FileNotFoundError(f"Split indices not found at {splits_path}. Run Phase 1 first.")
    if not cal_model_path.exists():
        raise FileNotFoundError(
            f"Calibrated Phase 2 bundle not found at {cal_model_path}. Run Phase 2 first."
        )

    phase2_bundle = joblib.load(cal_model_path)
    base_pipeline = phase2_bundle["base_pipeline"]
    calibrated_estimator = phase2_bundle["calibrated_estimator"]
    selected_method = str(phase2_bundle["selected_method"])
    expected_features = list(phase2_bundle["feature_columns"])

    with np.load(splits_path) as split_npz:
        train_idx = np.asarray(split_npz["train"], dtype=int)
        cal_idx = np.asarray(split_npz["calibration"], dtype=int)
        test_idx = np.asarray(split_npz["test"], dtype=int)

    X, y, reg_domains, feature_columns = load_phiusiil_dataset(csv_path, download=False)
    if feature_columns != expected_features:
        raise ValueError("Dataset feature columns do not match saved Phase 2 bundle.")

    dev_domains = set(reg_domains.iloc[np.concatenate([train_idx, cal_idx])].tolist())
    test_domains = set(reg_domains.iloc[test_idx].tolist())
    domain_overlap = len(dev_domains & test_domains)
    if domain_overlap != 0:
        raise AssertionError(
            f"Registrable domain overlap between train+calibration and test: {domain_overlap}"
        )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx].to_numpy(dtype=int)

    p_uncal = base_pipeline.predict_proba(X_test)[:, 1]
    p_cal = calibrated_estimator.predict_proba(X_test)[:, 1]

    uncal_cal_metrics = compute_calibration_metrics(y_test, p_uncal, n_bins=n_bins)
    cal_cal_metrics = compute_calibration_metrics(y_test, p_cal, n_bins=n_bins)

    uncal_cls_metrics = compute_classification_metrics(y_test, p_uncal, threshold=threshold)
    cal_cls_metrics = compute_classification_metrics(y_test, p_cal, threshold=threshold)

    deltas = {
        metric: float(cal_cal_metrics[metric] - uncal_cal_metrics[metric])
        for metric in ("log_loss", "brier_score", "ece", "mce", "roc_auc", "pr_auc")
    }

    print("=== Phase 3 Held-Out Test Split ===")
    print(f"Test rows:           {len(test_idx)}")
    print(f"Phishing rate:       {y_test.mean():.4%}")
    print(f"Unique domains:      {len(test_domains)}")
    print(f"Dev∩Test domains:    {domain_overlap}")
    print(f"Selected calibrator: {selected_method} ({phase2_bundle.get('fitted_params', {})})")
    print()
    print(format_test_comparison(uncal_cal_metrics, cal_cal_metrics, selected_method))
    print()
    print(f"=== Classification Metrics @ threshold={threshold:.2f} ===")
    for name, cls in (("uncalibrated", uncal_cls_metrics), (selected_method, cal_cls_metrics)):
        cm = cls["confusion_matrix"]
        print(
            f"  {name:14s} acc={cls['accuracy']:.6f} prec={cls['precision']:.6f} "
            f"rec={cls['recall']:.6f} f1={cls['f1']:.6f} "
            f"cm=[tn={cm['tn']}, fp={cm['fp']}, fn={cm['fn']}, tp={cm['tp']}]"
        )
    print()
    print(format_reliability_bins(uncal_cal_metrics["bins"], "Uncalibrated Test Reliability Bins"))
    print()
    print(
        format_reliability_bins(
            cal_cal_metrics["bins"],
            f"Calibrated ({selected_method}) Test Reliability Bins",
        )
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifact_dir / "phase3_test_evaluation.json"
    summary_payload: dict[str, Any] = {
        "phase": "phase3_final_test_evaluation",
        "test_split": {
            "rows": int(len(test_idx)),
            "phishing_count": int((y_test == 1).sum()),
            "legitimate_count": int((y_test == 0).sum()),
            "phishing_rate": float(y_test.mean()),
            "unique_domains": len(test_domains),
            "dev_vs_test_domain_overlap": domain_overlap,
        },
        "selected_method": selected_method,
        "fitted_params": phase2_bundle.get("fitted_params", {}),
        "uncalibrated": {
            "calibration": uncal_cal_metrics,
            "classification": uncal_cls_metrics,
        },
        "calibrated": {
            "calibration": cal_cal_metrics,
            "classification": cal_cls_metrics,
        },
        "deltas_calibrated_minus_uncalibrated": deltas,
        "test_evaluated": True,
        "artifacts": {
            "summary": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print()
    print(f"Saved final test evaluation to: {summary_path}")
    return summary_payload
