"""CLI entrypoint for Phase 2 post-hoc probability calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

from phishing_v2.phase1 import DEFAULT_ARTIFACT_DIR as DEFAULT_PHASE1_ARTIFACT_DIR
from phishing_v2.phase1 import DEFAULT_DATA_PATH
from phishing_v2.phase2 import DEFAULT_PHASE2_ARTIFACT_DIR, run_phase2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2: domain-grouped CV comparison and fitting of post-hoc calibrators."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to local PhiUSIIL_Phishing_URL_Dataset.csv.",
    )
    parser.add_argument(
        "--phase1-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE1_ARTIFACT_DIR,
        help="Directory containing Phase 1 model and split_indices.npz.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_PHASE2_ARTIFACT_DIR,
        help="Directory for saved Phase 2 calibrated model and JSON summary.",
    )
    parser.add_argument(
        "--n-cv-splits",
        type=int,
        default=5,
        help="Number of domain-grouped CV folds inside the calibration split.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="Number of equal-width probability bins for ECE/MCE.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for calibration CV splitting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_phase2(
        csv_path=args.csv_path,
        phase1_artifact_dir=args.phase1_artifact_dir,
        artifact_dir=args.artifact_dir,
        n_cv_splits=args.n_cv_splits,
        n_bins=args.n_bins,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
