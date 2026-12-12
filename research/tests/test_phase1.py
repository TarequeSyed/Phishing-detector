"""Unit tests for Phase 1 offline domain grouping, feature filtering, and split isolation."""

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

from phishing_v2.dataset import EXCLUDED_COLUMNS, prepare_phiusiil_dataframe  # noqa: E402
from phishing_v2.domains import extract_registrable_domain  # noqa: E402
from phishing_v2.phase1 import run_phase1  # noqa: E402
from phishing_v2.splits import make_domain_grouped_splits, summarize_splits  # noqa: E402


class TestOfflineRegistrableDomains(unittest.TestCase):
    def test_extracts_etld_plus_one_from_urls_offline(self) -> None:
        self.assertEqual(
            extract_registrable_domain("https://sub.a.example.co.uk:8443/login?x=1"),
            "example.co.uk",
        )
        self.assertEqual(
            extract_registrable_domain("https://hidok4f8zl.firebaseapp.com/"),
            "firebaseapp.com",
        )
        self.assertEqual(
            extract_registrable_domain("https://service-mitld.firebaseapp.com/"),
            "firebaseapp.com",
        )
        self.assertEqual(
            extract_registrable_domain("http://198.98.58.123/signin"),
            "198.98.58.123",
        )


class TestFeatureExclusionAndSplits(unittest.TestCase):
    def _make_synthetic_phiusiil_df(self, n_domains: int = 30) -> pd.DataFrame:
        rows = []
        for i in range(n_domains):
            # Raw PhiUSIIL: 1 = legitimate, 0 = phishing
            raw_label = 1 if i % 2 == 0 else 0
            base_domain = f"domain{i}.com"
            for sub in ("www", "login"):
                host = f"{sub}.{base_domain}"
                rows.append(
                    {
                        "FILENAME": f"{i}_{sub}.txt",
                        "URL": f"https://{host}/path",
                        "Domain": host,
                        "TLD": "com",
                        "Title": f"Title {i}",
                        "URLSimilarityIndex": 100.0 if raw_label == 1 else 45.0,
                        "TLDLegitimateProb": 0.52,
                        "URLCharProb": 0.06,
                        "URLLength": 20 + (0 if raw_label == 1 else 15),
                        "IsHTTPS": 1 if raw_label == 1 else 0,
                        "NoOfSubDomain": 1,
                        "label": raw_label,
                    }
                )
        return pd.DataFrame(rows)

    def test_excludes_identifiers_and_dataset_probabilities(self) -> None:
        df = self._make_synthetic_phiusiil_df(20)
        X, y, reg_domains, feature_cols = prepare_phiusiil_dataframe(df)

        self.assertEqual(feature_cols, ["URLLength", "IsHTTPS", "NoOfSubDomain"])
        self.assertTrue(set(feature_cols).isdisjoint(EXCLUDED_COLUMNS))
        self.assertEqual(reg_domains.nunique(), 20)
        # Raw label=0 -> is_phishing=1
        self.assertEqual(int((y == 1).sum()), int((df["label"] == 0).sum()))

    def test_domain_grouped_splits_have_zero_domain_overlap(self) -> None:
        df = self._make_synthetic_phiusiil_df(30)
        _, y, reg_domains, _ = prepare_phiusiil_dataframe(df)
        splits = make_domain_grouped_splits(y=y, groups=reg_domains, n_splits=5, random_state=42)
        summary = summarize_splits(y=y, groups=reg_domains, splits=splits)

        self.assertEqual(summary["total"]["rows"], len(df))
        for overlap in summary["domain_overlaps"].values():
            self.assertEqual(overlap, 0)
        for overlap in summary["index_overlaps"].values():
            self.assertEqual(overlap, 0)

    def test_phase1_run_leaves_test_unevaluated(self) -> None:
        df = self._make_synthetic_phiusiil_df(30)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "phiusiil.csv"
            artifact_dir = tmp_path / "artifacts"
            df.to_csv(csv_path, index=False)

            summary = run_phase1(
                csv_path=csv_path,
                artifact_dir=artifact_dir,
                download=False,
                n_splits=5,
                random_state=42,
            )

            self.assertFalse(summary["calibration_evaluated"])
            self.assertFalse(summary["test_evaluated"])
            saved = json.loads((artifact_dir / "phase1_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["test_evaluated"])
            self.assertTrue((artifact_dir / "logistic_regression_phase1.joblib").exists())
            with np.load(artifact_dir / "split_indices.npz") as splits_npz:
                self.assertEqual(
                    len(splits_npz["train"]) + len(splits_npz["calibration"]) + len(splits_npz["test"]),
                    len(df),
                )


if __name__ == "__main__":
    unittest.main()
