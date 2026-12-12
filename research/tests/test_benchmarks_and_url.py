"""Unit tests for multi-dataset benchmarks and offline URL-only scoring."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from phishing_v2.benchmarks import (  # noqa: E402
    prepare_custom_dataframe,
    run_three_phase_pipeline_on_arrays,
)
from phishing_v2.phase1 import train_baseline_logistic_regression  # noqa: E402
from phishing_v2.calibration import build_calibrator  # noqa: E402
from phishing_v2.url_lexical import extract_offline_url_features, score_offline_urls  # noqa: E402


class TestOfflineUrlLexical(unittest.TestCase):
    def test_extracts_offline_lexical_features_and_scores_urls(self) -> None:
        urls = [
            "https://www.example.com",
            "https://www.university.edu/research",
            "http://198.98.58.123/login?verify=1",
            "http://secure-login.weeblysite.com/auth",
            "https://sub.bank-verify.co.uk/signin",
            "https://www.wikipedia.org/wiki/Security",
        ]
        X = extract_offline_url_features(urls)
        self.assertEqual(len(X), 6)
        self.assertEqual(int(X.iloc[2]["is_domain_ip"]), 1)
        self.assertEqual(int(X.iloc[0]["is_https"]), 1)

        y = pd.Series([0, 0, 1, 1, 1, 0])
        pipe, _ = train_baseline_logistic_regression(X, y)
        cal = build_calibrator("temperature", pipe).fit(X, y.to_numpy())
        bundle = {"base_pipeline": pipe, "calibrated_estimator": cal}
        scored = score_offline_urls(urls[:2], bundle, threshold=0.5)
        self.assertEqual(list(scored["registrable_domain"]), ["example.com", "university.edu"])
        self.assertTrue(np.all((scored["p_calibrated"] >= 0.0) & (scored["p_calibrated"] <= 1.0)))


class TestCustomBenchmarkPipeline(unittest.TestCase):
    def test_prepare_and_run_custom_csv_with_url_grouping(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for i in range(60):
            is_phish = i % 2
            dom = f"host{i}.com"
            for sub in ("a", "b"):
                rows.append(
                    {
                        "url": f"https://{sub}.{dom}/p",
                        "f1": float((10 if is_phish else 2) + rng.normal(0, 1)),
                        "f2": float((1 if is_phish else 0) + rng.normal(0, 0.3)),
                        "status": "phishing" if is_phish else "legit",
                    }
                )
        df = pd.DataFrame(rows)
        X, y, groups, feat_cols, mode = prepare_custom_dataframe(
            df=df,
            target_column="status",
            positive_value="phishing",
            url_column="url",
        )
        self.assertEqual(mode, "registrable_domain")
        self.assertEqual(feat_cols, ["f1", "f2"])
        self.assertEqual(groups.nunique(), 60)

        with tempfile.TemporaryDirectory() as tmp:
            report = run_three_phase_pipeline_on_arrays(
                dataset_key="synthetic_custom",
                display_name="Synthetic Custom",
                source_note="unit test",
                X=X,
                y=y,
                groups=groups,
                feature_columns=feat_cols,
                grouping_mode=mode,
                excluded_columns=["url", "status"],
                artifact_dir=Path(tmp) / "bench",
                n_splits=5,
                n_cv_splits=3,
            )
            self.assertIn("phase3_test", report)
            for ov in report["split_summary"]["domain_overlaps"].values():
                self.assertEqual(ov, 0)


if __name__ == "__main__":
    unittest.main()
