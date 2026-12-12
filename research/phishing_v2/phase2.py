"""Phase 2: Post-hoc probability calibration on the calibration split (test remains locked)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .calibration import (
    CALIBRATION_METHODS,
    build_calibrator,
    evaluate_calibrators_cv,
    extract_calibrator_params,
    format_calibration_comparison,
    format_reliability_bins,
    select_best_method,
)
from .dataset import load_phiusiil_dataset
from .phase1 import DEFAULT_ARTIFACT_DIR as DEFAULT_PHASE1_ARTIFACT_DIR
from .phase1 import DEFAULT_DATA_PATH, RESEARCH_DIR

DEFAULT_PHASE2_ARTIFACT_DIR = RESEARCH_DIR / "artifacts" / "phase2"


def run_phase2(
    csv_path: Path = DEFAULT_DATA_PATH,
    phase1_artifact_dir: Path = DEFAULT_PHASE1_ARTIFACT_DIR,
    artifact_dir: Path = DEFAULT_PHASE2_ARTIFACT_DIR,
    n_cv_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare post-hoc calibrators on the calibration split and fit the winner.

    The Phase 1 base pipeline remains frozen, and the final `test` split is never
    evaluated or accessed during Phase 2.
    """
    model_path = phase1_artifact_dir / "logistic_regression_phase1.joblib"
    splits_path = phase1_artifact_dir / "split_indices.npz"
    if not model_path.exists() or not splits_path.exists():
        raise FileNotFoundError(
            f"Phase 1 artifacts not found in {phase1_artifact_dir}. Run Phase 1 first."
        )

    phase1_bundle = joblib.load(model_path)
    base_pipeline = phase1_bundle["pipeline"]
    expected_features = list(phase1_bundle["feature_columns"])

    with np.load(splits_path) as split_npz:
        cal_idx = np.asarray(split_npz["calibration"], dtype=int)
        test_count = int(len(split_npz["test"]))

    X, y, reg_domains, feature_columns = load_phiusiil_dataset(csv_path, download=False)
    if feature_columns != expected_features:
        raise ValueError(
            "Dataset feature columns do not match Phase 1 model feature columns."
        )

    # Slice strictly the calibration split; leave the held-out test split untouched.
    X_cal = X.iloc[cal_idx]
    y_cal = y.iloc[cal_idx]
    groups_cal = reg_domains.iloc[cal_idx]

    print("=== Phase 2 Calibration Split ===")
    print(f"Calibration rows:    {len(cal_idx)}")
    print(f"Phishing rate:       {y_cal.mean():.4%}")
    print(f"Unique domains:      {groups_cal.nunique()}")
    print(f"Domain-grouped CV:   {n_cv_splits} folds (StratifiedGroupKFold)")
    print()

    cv_results, _ = evaluate_calibrators_cv(
        base_pipeline=base_pipeline,
        X_cal=X_cal,
        y_cal=y_cal,
        groups_cal=groups_cal,
        methods=CALIBRATION_METHODS,
        n_splits=n_cv_splits,
        random_state=random_state,
        n_bins=n_bins,
    )
    selected_method = select_best_method(cv_results)

    print(format_calibration_comparison(cv_results))
    print()
    print(f"Selected calibrator (by lowest CV log-loss): {selected_method}")
    print()
    print(format_reliability_bins(cv_results["uncalibrated"]["bins"], "Uncalibrated Reliability Bins (CV)"))
    if selected_method != "uncalibrated":
        print()
        print(
            format_reliability_bins(
                cv_results[selected_method]["bins"],
                f"Selected ({selected_method}) Reliability Bins (CV)",
            )
        )

    final_calibrator = build_calibrator(selected_method, base_pipeline)
    final_calibrator.fit(X_cal, y_cal.to_numpy(dtype=int))
    fitted_params = extract_calibrator_params(selected_method, final_calibrator)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    cal_model_path = artifact_dir / "calibrated_model_phase2.joblib"
    summary_path = artifact_dir / "phase2_summary.json"

    joblib.dump(
        {
            "calibrated_estimator": final_calibrator,
            "base_pipeline": base_pipeline,
            "selected_method": selected_method,
            "fitted_params": fitted_params,
            "feature_columns": expected_features,
            "target_definition": phase1_bundle["target_definition"],
        },
        cal_model_path,
    )

    summary_payload: dict[str, Any] = {
        "phase": "phase2_calibration",
        "phase1_model_path": str(model_path),
        "calibration_split": {
            "rows": int(len(cal_idx)),
            "phishing_count": int((y_cal == 1).sum()),
            "legitimate_count": int((y_cal == 0).sum()),
            "phishing_rate": float(y_cal.mean()),
            "unique_domains": int(groups_cal.nunique()),
        },
        "cv_folds": int(n_cv_splits),
        "cv_results": cv_results,
        "selected_method": selected_method,
        "fitted_params": fitted_params,
        "calibration_evaluated": True,
        "test_evaluated": False,
        "held_out_test_rows": test_count,
        "artifacts": {
            "calibrated_model": str(cal_model_path),
            "summary": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print()
    print(f"Fitted `{selected_method}` on full calibration split; params={fitted_params}")
    print(f"Final test split:     NOT EVALUATED ({test_count} rows locked for Phase 3)")
    print(f"Saved artifacts to:   {artifact_dir}")

    return summary_payload
