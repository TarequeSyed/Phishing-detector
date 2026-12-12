"""UCI PhiUSIIL dataset loading, offline feature selection, and leakage-field exclusion."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .domains import extract_registrable_domains

UCI_PHIUSIIL_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)
DEFAULT_CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"

# Raw row/domain/text identifiers that must not enter the model.
IDENTIFIER_AND_TEXT_COLUMNS: tuple[str, ...] = (
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
)

# Dataset-derived probability / similarity fields computed across the dataset.
DATASET_PROBABILITY_COLUMNS: tuple[str, ...] = (
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",
)

TARGET_COLUMN = "label"

EXCLUDED_COLUMNS: frozenset[str] = frozenset(
    (*IDENTIFIER_AND_TEXT_COLUMNS, *DATASET_PROBABILITY_COLUMNS, TARGET_COLUMN)
)


def ensure_phiusiil_csv(csv_path: Path, download: bool = False) -> Path:
    """Return path to the local PhiUSIIL CSV, downloading from UCI only if requested."""
    if csv_path.exists():
        return csv_path

    if not download:
        raise FileNotFoundError(
            f"PhiUSIIL dataset not found at {csv_path}. "
            "Pass --download to fetch the archive from UCI ML Repository."
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(UCI_PHIUSIIL_ZIP_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError("Downloaded UCI archive does not contain a CSV file.")
        with zf.open(csv_members[0]) as src, csv_path.open("wb") as dst:
            dst.write(src.read())

    return csv_path


def select_model_feature_columns(columns: list[str]) -> list[str]:
    """Return model input columns after removing identifiers, dataset probabilities, and target."""
    feature_columns = [col for col in columns if col not in EXCLUDED_COLUMNS]
    overlap = set(feature_columns) & EXCLUDED_COLUMNS
    if overlap:
        raise AssertionError(f"Excluded columns leaked into features: {sorted(overlap)}")
    return feature_columns


def prepare_phiusiil_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Extract numeric model features, phishing target, and offline registrable-domain groups.

    In UCI PhiUSIIL, raw `label == 1` denotes legitimate websites and `label == 0`
    denotes phishing URLs. We convert this to `y = (label == 0).astype(int)` so that
    `1` represents phishing and `0` represents legitimate.
    """
    required = {"URL", "Domain", TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    feature_columns = select_model_feature_columns(list(df.columns))
    X = df[feature_columns].copy()

    non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns remained in model inputs: {non_numeric}")

    if X.isna().any().any():
        raise ValueError("Model input matrix contains missing values.")
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Model input matrix contains infinite values.")

    reg_domains = pd.Series(
        extract_registrable_domains(df["URL"], df["Domain"]),
        index=df.index,
        name="registrable_domain",
    )
    if (reg_domains == "").any():
        raise ValueError("Registrable domain extraction produced empty values.")

    # Raw PhiUSIIL label: 1 = legitimate, 0 = phishing -> binary target 1 = phishing.
    y = (df[TARGET_COLUMN] == 0).astype(int)
    y.name = "is_phishing"

    return X, y, reg_domains, feature_columns


def load_phiusiil_dataset(
    csv_path: Path,
    download: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load the PhiUSIIL CSV from disk and prepare offline features, target, and groups."""
    resolved = ensure_phiusiil_csv(csv_path, download=download)
    df = pd.read_csv(resolved)
    return prepare_phiusiil_dataframe(df)
