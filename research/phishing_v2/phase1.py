"""Phase 1: Offline PhiUSIIL loading, domain-grouped splits, and train-only logistic regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import (
    DATASET_PROBABILITY_COLUMNS,
    DEFAULT_CSV_NAME,
    IDENTIFIER_AND_TEXT_COLUMNS,
    TARGET_COLUMN,
    load_phiusiil_dataset,
)
from .splits import format_split_summary, make_domain_grouped_splits, summarize_splits

RESEARCH_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = RESEARCH_DIR / "data" / DEFAULT_CSV_NAME
DEFAULT_ARTIFACT_DIR = RESEARCH_DIR / "artifacts" / "phase1"


def train_baseline_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_iter: int = 1000,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit a standardized logistic regression classifier on the training split only.

    Calibration and test splits are intentionally excluded from this function so
    the held-out splits cannot be evaluated prematurely.
    """
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=max_iter, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)

    p_train = pipeline.predict_proba(X_train)[:, 1]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    train_metrics = {
        "train_rows": int(len(y_train)),
        "n_features": int(X_train.shape[1]),
        "n_iter": [int(v) for v in clf.n_iter_],
        "train_log_loss": float(log_loss(y_train, p_train)),
        "train_brier_score": float(brier_score_loss(y_train, p_train)),
        "train_roc_auc": float(roc_auc_score(y_train, p_train)),
    }
    return pipeline, train_metrics


def run_phase1(
    csv_path: Path = DEFAULT_DATA_PATH,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    download: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute Phase 1 end-to-end without evaluating on calibration or final test splits."""
    X, y, reg_domains, feature_columns = load_phiusiil_dataset(csv_path, download=download)
    splits = make_domain_grouped_splits(
        y=y,
        groups=reg_domains,
        n_splits=n_splits,
        random_state=random_state,
    )
    split_summary = summarize_splits(y=y, groups=reg_domains, splits=splits)

    print("=== Feature & Leakage Audit ===")
    print(f"Dataset path: {csv_path}")
    print(f"Target mapping: raw `{TARGET_COLUMN}` (1=legit, 0=phish) -> `is_phishing` (1=phish, 0=legit)")
    print(f"Excluded identifiers/text ({len(IDENTIFIER_AND_TEXT_COLUMNS)}): {list(IDENTIFIER_AND_TEXT_COLUMNS)}")
    print(f"Excluded dataset probabilities ({len(DATASET_PROBABILITY_COLUMNS)}): {list(DATASET_PROBABILITY_COLUMNS)}")
    print(f"Retained numeric model features ({len(feature_columns)}): {feature_columns}")
    print()
    print(format_split_summary(split_summary))
    print()

    # Train strictly on the training split; never touch calibration or test splits.
    train_idx = splits["train"]
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    pipeline, train_metrics = train_baseline_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        random_state=random_state,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "logistic_regression_phase1.joblib"
    splits_path = artifact_dir / "split_indices.npz"
    summary_path = artifact_dir / "phase1_summary.json"

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": feature_columns,
            "target_definition": "is_phishing (1=phishing, 0=legitimate; PhiUSIIL label == 0)",
        },
        model_path,
    )
    np.savez(
        splits_path,
        train=splits["train"],
        calibration=splits["calibration"],
        test=splits["test"],
    )

    summary_payload: dict[str, Any] = {
        "phase": "phase1_baseline",
        "dataset_path": str(csv_path),
        "grouping_key": "offline_registrable_domain",
        "excluded_identifiers_and_text": list(IDENTIFIER_AND_TEXT_COLUMNS),
        "excluded_dataset_probabilities": list(DATASET_PROBABILITY_COLUMNS),
        "feature_columns": feature_columns,
        "split_summary": split_summary,
        "train_fit_diagnostics": train_metrics,
        "calibration_evaluated": False,
        "test_evaluated": False,
        "artifacts": {
            "model": str(model_path),
            "splits": str(splits_path),
            "summary": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("=== Phase 1 Training Diagnostics (train split only) ===")
    print(f"Converged iterations: {train_metrics['n_iter']}")
    print(f"Train log-loss:       {train_metrics['train_log_loss']:.6f}")
    print(f"Train Brier score:    {train_metrics['train_brier_score']:.6f}")
    print(f"Train ROC-AUC:        {train_metrics['train_roc_auc']:.6f}")
    print("Calibration split:    NOT EVALUATED (reserved for Phase 2 calibration)")
    print("Final test split:     NOT EVALUATED (locked until calibration is ready)")
    print(f"Saved artifacts to:   {artifact_dir}")

    return summary_payload
