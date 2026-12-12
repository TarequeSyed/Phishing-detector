"""Unit tests for Phase 2 calibration metrics, CV comparison, and test-split isolation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from phishing_v2.calibration import (  # noqa: E402
    compute_calibration_metrics,
    evaluate_calibrators_cv,
    select_best_method,
)
from phishing_v2.phase1 import run_phase1  # noqa: E402
from phishing_v2.phase2 import run_phase2  # noqa: E402


class TestCalibrationMetrics(unittest.TestCase):
    def test_perfect_probabilities_have_zero_ece_and_brier(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.0, 1.0, 1.0])
        metrics = compute_calibration_metrics(y, p, n_bins=10)
        self.assertAlmostEqual(metrics["ece"], 0.0, places=10)
        self.assertAlmostEqual(metrics["brier_score"], 0.0, places=10)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=10)

    def test_miscalibrated_probabilities_report_nonzero_ece(self) -> None:
        y = np.array([0, 1, 0, 1])
        p = np.array([0.9, 0.9, 0.9, 0.9])
        metrics = compute_calibration_metrics(y, p, n_bins=10)
        self.assertAlmostEqual(metrics["ece"], 0.4, places=6)
        self.assertAlmostEqual(metrics["mce"], 0.4, places=6)


class TestPhase2CalibrationFlow(unittest.TestCase):
    def _make_synthetic_phiusiil_df(self, n_domains: int = 80) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        rows = []
        for i in range(n_domains):
            raw_label = 1 if i % 2 == 0 else 0
            base_domain = f"dom{i}.com"
            for sub in ("www", "app"):
                host = f"{sub}.{base_domain}"
                noise = float(rng.normal(0.0, 6.0))
                url_len = max(10, int((25 if raw_label == 1 else 45) + noise))
                rows.append(
                    {
                        "FILENAME": f"{i}_{sub}.txt",
                        "URL": f"https://{host}/login",
                        "Domain": host,
                        "TLD": "com",
                        "Title": f"Site {i}",
                        "URLSimilarityIndex": 100.0 if raw_label == 1 else 40.0,
                        "TLDLegitimateProb": 0.52,
                        "URLCharProb": 0.06,
                        "URLLength": url_len,
                        "IsHTTPS": 1 if (raw_label == 1 or i % 5 == 0) else 0,
                        "NoOfSubDomain": 1,
                        "label": raw_label,
                    }
                )
        return pd.DataFrame(rows)

    def test_cv_comparison_and_selection(self) -> None:
        df = self._make_synthetic_phiusiil_df(60)
        feature_cols = ["URLLength", "IsHTTPS", "NoOfSubDomain"]
        X = df[feature_cols]
        y = (df["label"] == 0).astype(int)
        groups = pd.Series([f"dom{i // 2}.com" for i in range(len(df))])

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=100.0, max_iter=500, random_state=42)),
            ]
        )
        pipe.fit(X.iloc[:60], y.iloc[:60])

        cv_results, oof_probs = evaluate_calibrators_cv(
            base_pipeline=pipe,
            X_cal=X.iloc[60:].reset_index(drop=True),
            y_cal=y.iloc[60:].reset_index(drop=True),
            groups_cal=groups.iloc[60:].reset_index(drop=True),
            n_splits=3,
            random_state=42,
        )
        best = select_best_method(cv_results)
        self.assertIn(best, cv_results)
        self.assertEqual(len(oof_probs[best]), len(df) - 60)

    def test_run_phase2_keeps_test_unevaluated(self) -> None:
        df = self._make_synthetic_phiusiil_df(80)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "phiusiil.csv"
            p1_dir = tmp_path / "phase1"
            p2_dir = tmp_path / "phase2"
            df.to_csv(csv_path, index=False)

            run_phase1(csv_path=csv_path, artifact_dir=p1_dir, n_splits=5, random_state=42)
            summary = run_phase2(
                csv_path=csv_path,
                phase1_artifact_dir=p1_dir,
                artifact_dir=p2_dir,
                n_cv_splits=3,
                random_state=42,
            )

            self.assertTrue(summary["calibration_evaluated"])
            self.assertFalse(summary["test_evaluated"])

            saved_summary = json.loads((p2_dir / "phase2_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(saved_summary["test_evaluated"])

            bundle = joblib.load(p2_dir / "calibrated_model_phase2.joblib")
            probs = bundle["calibrated_estimator"].predict_proba(
                df[["URLLength", "IsHTTPS", "NoOfSubDomain"]].iloc[:5]
            )[:, 1]
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))


if __name__ == "__main__":
    unittest.main()
