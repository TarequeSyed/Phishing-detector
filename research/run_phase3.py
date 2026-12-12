"""CLI entrypoint for Phase 3 final held-out test evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from phishing_v2.phase1 import DEFAULT_ARTIFACT_DIR as DEFAULT_PHASE1_ARTIFACT_DIR
from phishing_v2.phase1 import DEFAULT_DATA_PATH
from phishing_v2.phase2 import DEFAULT_PHASE2_ARTIFACT_DIR
from phishing_v2.phase3 import DEFAULT_PHASE3_ARTIFACT_DIR, run_phase3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3: final evaluation of uncalibrated vs calibrated model on test split."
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
        help="Directory containing Phase 1 split_indices.npz.",
    )
    parser.add_argument(
        "--phase2-artifact-dir",
        type=Path,
        default=DEFAULT_PHASE2_ARTIFACT_DIR,
        help="Directory containing Phase 2 calibrated_model_phase2.joblib.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_PHASE3_ARTIFACT_DIR,
        help="Directory for saved Phase 3 test evaluation JSON.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=10,
        help="Number of equal-width probability bins for ECE/MCE.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for binary classification metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_phase3(
        csv_path=args.csv_path,
        phase1_artifact_dir=args.phase1_artifact_dir,
        phase2_artifact_dir=args.phase2_artifact_dir,
        artifact_dir=args.artifact_dir,
        n_bins=args.n_bins,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
