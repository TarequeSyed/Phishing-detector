"""Purely offline lexical URL feature extraction and cross-dataset transfer evaluation."""

from __future__ import annotations

import ipaddress
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd

from .benchmarks import DATASET_REGISTRY, DEFAULT_DATA_DIR, ensure_dataset_csv
from .calibration import (
    build_calibrator,
    compute_calibration_metrics,
    extract_calibrator_params,
)
from .domains import _OFFLINE_EXTRACTOR, extract_registrable_domain, extract_registrable_domains
from .phase1 import DEFAULT_DATA_PATH, RESEARCH_DIR, train_baseline_logistic_regression
from .phase3 import compute_classification_metrics
from .splits import make_domain_grouped_splits

DEFAULT_URL_LEXICAL_DIR = RESEARCH_DIR / "artifacts" / "url_lexical"

LEXICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "is_https",
    "is_domain_ip",
    "tld_length",
    "subdomain_count",
    "letter_ratio",
    "digit_ratio",
    "special_ratio",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "qmark_count",
    "equals_count",
    "at_count",
    "pct_count",
    "char_entropy",
)


def extract_offline_url_features(urls: Sequence[str]) -> pd.DataFrame:
    """Extract 20 strictly offline lexical features from raw URL strings."""
    records: list[dict[str, float | int]] = []
    for raw in urls:
        u = str(raw or "").strip()
        parsed = urlparse(u if "://" in u else f"http://{u}")
        ext = _OFFLINE_EXTRACTOR(u)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""

        length = max(len(u), 1)
        letters = sum(c.isalpha() for c in u)
        digits = sum(c.isdigit() for c in u)
        specials = sum(not c.isalnum() for c in u)

        try:
            ipaddress.ip_address(host)
            is_ip = 1
        except ValueError:
            is_ip = 0

        counts = Counter(u)
        entropy = -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())
        sub_count = len([s for s in ext.subdomain.split(".") if s]) if ext.subdomain else 0

        records.append(
            {
                "url_length": len(u),
                "host_length": len(host),
                "path_length": len(path),
                "query_length": len(query),
                "is_https": int(parsed.scheme.lower() == "https"),
                "is_domain_ip": is_ip,
                "tld_length": len(ext.suffix),
                "subdomain_count": sub_count,
                "letter_ratio": letters / length,
                "digit_ratio": digits / length,
                "special_ratio": specials / length,
                "dot_count": u.count("."),
                "hyphen_count": u.count("-"),
                "underscore_count": u.count("_"),
                "slash_count": u.count("/"),
                "qmark_count": u.count("?"),
                "equals_count": u.count("="),
                "at_count": u.count("@"),
                "pct_count": u.count("%"),
                "char_entropy": entropy,
            }
        )
    return pd.DataFrame(records, columns=list(LEXICAL_FEATURE_COLUMNS))


def train_and_evaluate_url_lexical_transfer(
    phiusiil_csv: Path = DEFAULT_DATA_PATH,
    splits_npz: Path = RESEARCH_DIR / "artifacts" / "phase1" / "split_indices.npz",
    hannousse_csv: Path = RESEARCH_DIR / "data" / "hannousse_dataset_phishing.csv",
    artifact_dir: Path = DEFAULT_URL_LEXICAL_DIR,
    download: bool = True,
) -> dict[str, Any]:
    """Train & temperature-calibrate an offline URL-only model on PhiUSIIL and evaluate transfer."""
    if not phiusiil_csv.exists() and download:
        ensure_dataset_csv(DATASET_REGISTRY["phiusiil"], data_dir=phiusiil_csv.parent, download=True)
    if not hannousse_csv.exists() and download:
        ensure_dataset_csv(DATASET_REGISTRY["hannousse"], data_dir=hannousse_csv.parent, download=True)

    phi = pd.read_csv(phiusiil_csv, usecols=["URL", "Domain", "label"])
    y_phi = (phi["label"] == 0).astype(int)

    if splits_npz.exists():
        with np.load(splits_npz) as sp:
            tr_idx = np.asarray(sp["train"], dtype=int)
            cal_idx = np.asarray(sp["calibration"], dtype=int)
            te_idx = np.asarray(sp["test"], dtype=int)
    else:
        reg_domains = pd.Series(
            extract_registrable_domains(phi["URL"], phi["Domain"]),
            index=phi.index,
            name="registrable_domain",
        )
        splits = make_domain_grouped_splits(y=y_phi, groups=reg_domains, n_splits=5, random_state=42)
        tr_idx = splits["train"]
        cal_idx = splits["calibration"]
        te_idx = splits["test"]

    X_phi = extract_offline_url_features(phi["URL"].tolist())

    base_pipe, train_diag = train_baseline_logistic_regression(
        X_phi.iloc[tr_idx], y_phi.iloc[tr_idx]
    )
    calibrator = build_calibrator("temperature", base_pipe)
    calibrator.fit(X_phi.iloc[cal_idx], y_phi.iloc[cal_idx].to_numpy(dtype=int))
    cal_params = extract_calibrator_params("temperature", calibrator)

    evaluations: dict[str, dict[str, Any]] = {}
    datasets_to_eval: list[tuple[str, pd.DataFrame, np.ndarray]] = [
        (
            "phiusiil_test",
            X_phi.iloc[te_idx],
            y_phi.iloc[te_idx].to_numpy(dtype=int),
        )
    ]

    if hannousse_csv.exists():
        han = pd.read_csv(hannousse_csv, usecols=["url", "status"])
        X_han = extract_offline_url_features(han["url"].tolist())
        y_han = (han["status"] == "phishing").astype(int).to_numpy(dtype=int)
        datasets_to_eval.append(("hannousse_external", X_han, y_han))

    for eval_name, X_ev, y_ev in datasets_to_eval:
        p_u = base_pipe.predict_proba(X_ev)[:, 1]
        p_c = calibrator.predict_proba(X_ev)[:, 1]
        evaluations[eval_name] = {
            "rows": int(len(y_ev)),
            "phishing_rate": float(y_ev.mean()),
            "uncalibrated": {
                "calibration": compute_calibration_metrics(y_ev, p_u, n_bins=10),
                "classification": compute_classification_metrics(y_ev, p_u, threshold=0.5),
            },
            "calibrated": {
                "calibration": compute_calibration_metrics(y_ev, p_c, n_bins=10),
                "classification": compute_classification_metrics(y_ev, p_c, threshold=0.5),
            },
        }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifact_dir / "url_lexical_bundle.joblib"
    summary_path = artifact_dir / "url_lexical_summary.json"

    joblib.dump(
        {
            "base_pipeline": base_pipe,
            "calibrated_estimator": calibrator,
            "feature_columns": list(LEXICAL_FEATURE_COLUMNS),
            "cal_params": cal_params,
        },
        bundle_path,
    )

    summary = {
        "feature_columns": list(LEXICAL_FEATURE_COLUMNS),
        "train_diagnostics": train_diag,
        "cal_params": cal_params,
        "evaluations": evaluations,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def score_offline_urls(
    urls: Sequence[str],
    bundle: dict[str, Any],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score raw URLs strictly offline using the saved lexical bundle."""
    cleaned = [str(u).strip() for u in urls if str(u).strip()]
    if not cleaned:
        return pd.DataFrame()

    X = extract_offline_url_features(cleaned)
    p_uncal = bundle["base_pipeline"].predict_proba(X)[:, 1]
    p_cal = bundle["calibrated_estimator"].predict_proba(X)[:, 1]

    rows = []
    for i, url in enumerate(cleaned):
        reg_domain = extract_registrable_domain(url)
        prob_c = float(p_cal[i])
        rows.append(
            {
                "url": url,
                "registrable_domain": reg_domain,
                "p_uncalibrated": float(p_uncal[i]),
                "p_calibrated": prob_c,
                "verdict": "Phishing" if prob_c >= threshold else "Legitimate",
                "is_https": int(X.iloc[i]["is_https"]),
                "url_length": int(X.iloc[i]["url_length"]),
                "subdomain_count": int(X.iloc[i]["subdomain_count"]),
                "char_entropy": round(float(X.iloc[i]["char_entropy"]), 3),
            }
        )
    return pd.DataFrame(rows)
