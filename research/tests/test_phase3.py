"""Unit tests for Phase 3 final held-out test evaluation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RESEARCH_DIR = Path(__file__).resolve().parents[1]
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))

from phishing_v2.phase1 import run_phase1  # noqa: E402
from phishing_v2.phase2 import run_phase2  # noqa: E402
from phishing_v2.phase3 import run_phase3  # noqa: E402


class TestPhase3Evaluation(unittest.TestCase):
    def _make_synthetic_phiusiil_df(self, n_domains: int = 80) -> pd.DataFrame:
        rng = np.random.default_rng(99)
        rows = []
        for i in range(n_domains):
            raw_label = 1 if i % 2 == 0 else 0
            base_domain = f"site{i}.org"
            for sub in ("www", "portal"):
                host = f"{sub}.{base_domain}"
                noise = float(rng.normal(0.0, 5.0))
                rows.append(
                    {
                        "FILENAME": f"{i}_{sub}.txt",
                        "URL": f"https://{host}/index",
                        "Domain": host,
                        "TLD": "org",
                        "Title": f"Portal {i}",
                        "URLSimilarityIndex": 100.0 if raw_label == 1 else 35.0,
                        "TLDLegitimateProb": 0.08,
                        "URLCharProb": 0.05,
                        "URLLength": max(10, int((22 if raw_label == 1 else 44) + noise)),
                        "IsHTTPS": 1 if (raw_label == 1 or i % 4 == 0) else 0,
                        "NoOfSubDomain": 1,
                        "label": raw_label,
                    }
                )
        return pd.DataFrame(rows)

    def test_phase3_evaluates_held_out_test_and_writes_report(self) -> None:
        df = self._make_synthetic_phiusiil_df(80)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "phiusiil.csv"
            p1_dir = tmp_path / "phase1"
            p2_dir = tmp_path / "phase2"
            p3_dir = tmp_path / "phase3"
            df.to_csv(csv_path, index=False)

            run_phase1(csv_path=csv_path, artifact_dir=p1_dir, n_splits=5, random_state=42)
            run_phase2(
                csv_path=csv_path,
                phase1_artifact_dir=p1_dir,
                artifact_dir=p2_dir,
                n_cv_splits=3,
                random_state=42,
            )
            summary = run_phase3(
                csv_path=csv_path,
                phase1_artifact_dir=p1_dir,
                phase2_artifact_dir=p2_dir,
                artifact_dir=p3_dir,
            )

            self.assertTrue(summary["test_evaluated"])
            self.assertEqual(summary["test_split"]["dev_vs_test_domain_overlap"], 0)
            self.assertIn("log_loss", summary["deltas_calibrated_minus_uncalibrated"])

            saved = json.loads((p3_dir / "phase3_test_evaluation.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["test_evaluated"])
            cm = saved["calibrated"]["classification"]["confusion_matrix"]
            self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], saved["test_split"]["rows"])


if __name__ == "__main__":
    unittest.main()
