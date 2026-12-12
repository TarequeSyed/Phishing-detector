"""CLI script to run all dataset benchmarks and the offline URL-only transfer model."""

from __future__ import annotations

import argparse

from phishing_v2.benchmarks import DATASET_REGISTRY, run_benchmark_by_key
from phishing_v2.url_lexical import train_and_evaluate_url_lexical_transfer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1-3 calibration benchmarks across all datasets."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download any missing dataset CSVs before running.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in DATASET_REGISTRY:
        print(f"Running 3-phase calibration benchmark for: {key} ...")
        report = run_benchmark_by_key(key, download=args.download)
        uncal = report["phase3_test"]["uncalibrated"]["calibration"]
        cal = report["phase3_test"]["calibrated"]["calibration"]
        print(
            f"  [{key}] winner={report['selected_method']} | "
            f"log_loss {uncal['log_loss']:.6f} -> {cal['log_loss']:.6f} | "
            f"ece {uncal['ece']:.6f} -> {cal['ece']:.6f} | "
            f"auc={cal['roc_auc']:.6f}"
        )

    print("Training offline URL-only lexical transfer model on PhiUSIIL...")
    url_summary = train_and_evaluate_url_lexical_transfer()
    for eval_name, res in url_summary["evaluations"].items():
        cal = res["calibrated"]["calibration"]
        cls = res["calibrated"]["classification"]
        print(
            f"  [url_lexical -> {eval_name}] rows={res['rows']} "
            f"log_loss={cal['log_loss']:.4f} auc={cal['roc_auc']:.4f} acc={cls['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
