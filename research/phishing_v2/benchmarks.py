"""Multi-dataset calibration benchmark runner (PhiUSIIL, Hannousse, Vrbancic, and custom CSVs)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests

from .calibration import (
    CALIBRATION_METHODS,
    build_calibrator,
    compute_calibration_metrics,
    evaluate_calibrators_cv,
    extract_calibrator_params,
    select_best_method,
)
from .dataset import (
    DATASET_PROBABILITY_COLUMNS,
    DEFAULT_CSV_NAME,
    IDENTIFIER_AND_TEXT_COLUMNS,
    ensure_phiusiil_csv,
    load_phiusiil_dataset,
)
from .domains import extract_registrable_domains
from .phase1 import RESEARCH_DIR, train_baseline_logistic_regression
from .phase3 import compute_classification_metrics
from .splits import make_domain_grouped_splits, summarize_splits

DEFAULT_DATA_DIR = RESEARCH_DIR / "data"
DEFAULT_BENCHMARK_DIR = RESEARCH_DIR / "artifacts" / "benchmarks"


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration describing a phishing CSV dataset for the 3-phase pipeline."""

    key: str
    display_name: str
    csv_name: str
    download_url: str
    source_note: str
    target_column: str
    positive_value: Any
    url_column: str | None
    excluded_columns: tuple[str, ...]
    grouping_mode: str


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "phiusiil": DatasetSpec(
        key="phiusiil",
        display_name="UCI PhiUSIIL Phishing URLs",
        csv_name=DEFAULT_CSV_NAME,
        download_url="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        source_note="UCI ML Repository (ID 967) — 235,795 URLs, 47 offline structural/content features",
        target_column="label",
        positive_value=0,
        url_column="URL",
        excluded_columns=(*IDENTIFIER_AND_TEXT_COLUMNS, *DATASET_PROBABILITY_COLUMNS, "label"),
        grouping_mode="registrable_domain",
    ),
    "hannousse": DatasetSpec(
        key="hannousse",
        display_name="Hannousse & Yahiouche (2021)",
        csv_name="hannousse_dataset_phishing.csv",
        download_url="https://raw.githubusercontent.com/Khiladi-786/Phishing_Deployment/main/dataset_phishing.csv",
        source_note="Hannousse & Yahiouche benchmark — 11,430 URLs, 87 numeric features",
        target_column="status",
        positive_value="phishing",
        url_column="url",
        excluded_columns=("url", "status"),
        grouping_mode="registrable_domain",
    ),
    "vrbancic": DatasetSpec(
        key="vrbancic",
        display_name="Vrbancic Phishing Websites (Full)",
        csv_name="vrbancic_dataset_full.csv",
        download_url="https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/dataset_full.csv",
        source_note="Vrbancic (Mendeley / SoftwareX) — 88,647 samples, 111 numeric features (no raw URL column)",
        target_column="phishing",
        positive_value=1,
        url_column=None,
        excluded_columns=("phishing",),
        grouping_mode="stratified_rows",
    ),
}


def ensure_dataset_csv(spec: DatasetSpec, data_dir: Path = DEFAULT_DATA_DIR, download: bool = False) -> Path:
    """Ensure the CSV for `spec` exists locally, downloading if requested."""
    csv_path = data_dir / spec.csv_name
    if spec.key == "phiusiil":
        return ensure_phiusiil_csv(csv_path, download=download)
    if csv_path.exists():
        return csv_path
    if not download:
        raise FileNotFoundError(
            f"Dataset {spec.key!r} not found at {csv_path}. Pass download=True to fetch it."
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(spec.download_url, timeout=60)
    resp.raise_for_status()
    csv_path.write_bytes(resp.content)
    return csv_path


def prepare_custom_dataframe(
    df: pd.DataFrame,
    target_column: str,
    positive_value: Any,
    url_column: str | None = None,
    excluded_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], str]:
    """Prepare features, binary phishing target, and grouping series from an arbitrary DataFrame."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column!r} not found in CSV.")

    drop_set = set(excluded_columns) | {target_column}
    if url_column:
        if url_column not in df.columns:
            raise ValueError(f"URL column {url_column!r} not found in CSV.")
        drop_set.add(url_column)

    candidate_cols = [c for c in df.columns if c not in drop_set]
    X = df[candidate_cols].select_dtypes(include=["number"]).copy()
    if X.shape[1] == 0:
        raise ValueError("No numeric model feature columns found after excluding identifiers/target.")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    valid_idx = X.index

    y = (df.loc[valid_idx, target_column].astype(str) == str(positive_value)).astype(int)
    y.name = "is_phishing"

    if url_column:
        groups = pd.Series(
            extract_registrable_domains(df.loc[valid_idx, url_column]),
            index=valid_idx,
            name="registrable_domain",
        )
        grouping_mode = "registrable_domain"
    else:
        groups = pd.Series(
            [f"row_{i}" for i in range(len(valid_idx))],
            index=valid_idx,
            name="row_id",
        )
        grouping_mode = "stratified_rows"

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    return X, y, groups, list(X.columns), grouping_mode


def load_benchmark_dataset(
    spec: DatasetSpec,
    data_dir: Path = DEFAULT_DATA_DIR,
    download: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], str]:
    """Load a registered dataset into `(X, y, groups, feature_columns, grouping_mode)`."""
    csv_path = ensure_dataset_csv(spec, data_dir=data_dir, download=download)
    if spec.key == "phiusiil":
        X, y, reg_domains, feature_cols = load_phiusiil_dataset(csv_path, download=False)
        return X, y, reg_domains, feature_cols, spec.grouping_mode

    df = pd.read_csv(csv_path)
    return prepare_custom_dataframe(
        df=df,
        target_column=spec.target_column,
        positive_value=spec.positive_value,
        url_column=spec.url_column,
        excluded_columns=spec.excluded_columns,
    )


def run_three_phase_pipeline_on_arrays(
    dataset_key: str,
    display_name: str,
    source_note: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    feature_columns: list[str],
    grouping_mode: str,
    excluded_columns: list[str],
    artifact_dir: Path,
    n_splits: int = 5,
    n_cv_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Phases 1 -> 2 -> 3 end-to-end on `(X, y, groups)` and cache artifacts."""
    splits = make_domain_grouped_splits(
        y=y,
        groups=groups,
        n_splits=n_splits,
        random_state=random_state,
    )
    split_summary = summarize_splits(y=y, groups=groups, splits=splits)

    train_idx = splits["train"]
    cal_idx = splits["calibration"]
    test_idx = splits["test"]

    base_pipeline, train_metrics = train_baseline_logistic_regression(
        X_train=X.iloc[train_idx],
        y_train=y.iloc[train_idx],
        random_state=random_state,
    )

    X_cal = X.iloc[cal_idx]
    y_cal = y.iloc[cal_idx]
    groups_cal = groups.iloc[cal_idx]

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
    final_calibrator = build_calibrator(selected_method, base_pipeline)
    final_calibrator.fit(X_cal, y_cal.to_numpy(dtype=int))
    fitted_params = extract_calibrator_params(selected_method, final_calibrator)

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx].to_numpy(dtype=int)
    p_uncal = base_pipeline.predict_proba(X_test)[:, 1]
    p_cal = final_calibrator.predict_proba(X_test)[:, 1]

    uncal_test = compute_calibration_metrics(y_test, p_uncal, n_bins=n_bins)
    cal_test = compute_calibration_metrics(y_test, p_cal, n_bins=n_bins)
    uncal_cls = compute_classification_metrics(y_test, p_uncal, threshold=0.5)
    cal_cls = compute_classification_metrics(y_test, p_cal, threshold=0.5)

    coef = base_pipeline.named_steps["clf"].coef_[0]
    weight_pairs = sorted(
        zip(feature_columns, coef.tolist()),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    top_weights = [
        {"feature": feat, "weight": float(w)} for feat, w in weight_pairs[:20]
    ]

    deltas = {
        metric: float(cal_test[metric] - uncal_test[metric])
        for metric in ("log_loss", "brier_score", "ece", "mce", "roc_auc", "pr_auc")
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifact_dir / "model_bundle.joblib"
    report_path = artifact_dir / "report.json"

    joblib.dump(
        {
            "base_pipeline": base_pipeline,
            "calibrated_estimator": final_calibrator,
            "selected_method": selected_method,
            "fitted_params": fitted_params,
            "feature_columns": feature_columns,
        },
        bundle_path,
    )

    report: dict[str, Any] = {
        "dataset_key": dataset_key,
        "display_name": display_name,
        "source_note": source_note,
        "grouping_mode": grouping_mode,
        "excluded_columns": excluded_columns,
        "feature_columns": feature_columns,
        "n_features": len(feature_columns),
        "split_summary": split_summary,
        "train_fit_diagnostics": train_metrics,
        "phase2_cv_results": cv_results,
        "selected_method": selected_method,
        "fitted_params": fitted_params,
        "phase3_test": {
            "uncalibrated": {"calibration": uncal_test, "classification": uncal_cls},
            "calibrated": {"calibration": cal_test, "classification": cal_cls},
            "deltas": deltas,
            "test_probs_preview": {
                "y_true": y_test[:2000].tolist(),
                "p_uncal": np.round(p_uncal[:2000], 6).tolist(),
                "p_cal": np.round(p_cal[:2000], 6).tolist(),
            },
        },
        "top_feature_weights": top_weights,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_benchmark_by_key(
    dataset_key: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    download: bool = False,
) -> dict[str, Any]:
    """Run Phases 1-3 for a registered dataset key and save benchmark report."""
    if dataset_key not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset key {dataset_key!r}.")
    spec = DATASET_REGISTRY[dataset_key]
    X, y, groups, feature_cols, grouping_mode = load_benchmark_dataset(
        spec, data_dir=data_dir, download=download
    )
    return run_three_phase_pipeline_on_arrays(
        dataset_key=spec.key,
        display_name=spec.display_name,
        source_note=spec.source_note,
        X=X,
        y=y,
        groups=groups,
        feature_columns=feature_cols,
        grouping_mode=grouping_mode,
        excluded_columns=list(spec.excluded_columns),
        artifact_dir=benchmark_dir / spec.key,
    )


def load_cached_benchmark_reports(benchmark_dir: Path = DEFAULT_BENCHMARK_DIR) -> dict[str, dict[str, Any]]:
    """Load all cached benchmark `report.json` files keyed by `dataset_key`."""
    reports: dict[str, dict[str, Any]] = {}
    if not benchmark_dir.exists():
        return reports
    for sub in sorted(benchmark_dir.iterdir()):
        report_file = sub / "report.json"
        if report_file.exists():
            reports[sub.name] = json.loads(report_file.read_text(encoding="utf-8"))
    return reports
