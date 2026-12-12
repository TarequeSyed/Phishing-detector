"""CLI entrypoint for Phase 1 offline phishing baseline setup and training."""

from __future__ import annotations

import argparse
from pathlib import Path

from phishing_v2.phase1 import DEFAULT_ARTIFACT_DIR, DEFAULT_DATA_PATH, run_phase1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1: domain-grouped PhiUSIIL split and train-only logistic regression."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to local PhiUSIIL_Phishing_URL_Dataset.csv.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for saved Phase 1 model, split indices, and JSON summary.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the UCI PhiUSIIL archive if --csv-path is missing.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of StratifiedGroupKFold folds (default 5 -> 60/20/20 train/cal/test).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for domain-grouped splitting and LogisticRegression.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_phase1(
        csv_path=args.csv_path,
        artifact_dir=args.artifact_dir,
        download=args.download,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
