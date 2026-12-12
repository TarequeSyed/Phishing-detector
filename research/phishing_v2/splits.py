"""Domain-grouped stratified splitting and overlap verification."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_domain_grouped_splits(
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Create disjoint train / calibration / test splits grouped by registrable domain.

    With the default `n_splits=5`, 3 folds (60%) form `train`, 1 fold (20%) forms
    `calibration`, and 1 fold (20%) forms the held-out `test` set.
    """
    if n_splits < 3:
        raise ValueError("n_splits must be at least 3 to form train, calibration, and test splits.")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_indices = [val_idx for _, val_idx in splitter.split(np.zeros(len(y)), y, groups)]

    train_idx = np.sort(np.concatenate(fold_indices[: n_splits - 2]))
    calibration_idx = np.sort(fold_indices[n_splits - 2])
    test_idx = np.sort(fold_indices[n_splits - 1])

    return {
        "train": train_idx,
        "calibration": calibration_idx,
        "test": test_idx,
    }


def summarize_splits(
    y: pd.Series,
    groups: pd.Series,
    splits: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute split counts, class balance, and domain-overlap checks; assert zero leakage."""
    total_rows = len(y)
    total_domains = int(groups.nunique())

    split_stats: dict[str, dict[str, Any]] = {}
    domain_sets: dict[str, set[str]] = {}
    index_sets: dict[str, set[int]] = {}

    for name, idx in splits.items():
        idx_arr = np.asarray(idx, dtype=int)
        y_split = y.iloc[idx_arr]
        g_split = groups.iloc[idx_arr]
        dom_set = set(g_split.tolist())

        n_rows = int(len(idx_arr))
        n_phishing = int((y_split == 1).sum())
        n_legitimate = int((y_split == 0).sum())

        split_stats[name] = {
            "rows": n_rows,
            "row_share": n_rows / total_rows if total_rows else 0.0,
            "phishing_count": n_phishing,
            "legitimate_count": n_legitimate,
            "phishing_rate": n_phishing / n_rows if n_rows else 0.0,
            "legitimate_rate": n_legitimate / n_rows if n_rows else 0.0,
            "unique_domains": len(dom_set),
        }
        domain_sets[name] = dom_set
        index_sets[name] = set(idx_arr.tolist())

    domain_overlaps: dict[str, int] = {}
    index_overlaps: dict[str, int] = {}
    for left, right in combinations(splits.keys(), 2):
        pair_key = f"{left}__vs__{right}"
        dom_overlap = len(domain_sets[left] & domain_sets[right])
        idx_overlap = len(index_sets[left] & index_sets[right])
        domain_overlaps[pair_key] = dom_overlap
        index_overlaps[pair_key] = idx_overlap

        if dom_overlap != 0:
            raise AssertionError(
                f"Registrable domain overlap detected between {left} and {right}: {dom_overlap}"
            )
        if idx_overlap != 0:
            raise AssertionError(
                f"Row index overlap detected between {left} and {right}: {idx_overlap}"
            )

    covered_rows = sum(stats["rows"] for stats in split_stats.values())
    if covered_rows != total_rows:
        raise AssertionError(f"Split rows ({covered_rows}) != total rows ({total_rows}).")

    total_phishing = int((y == 1).sum())
    total_legitimate = int((y == 0).sum())

    return {
        "total": {
            "rows": total_rows,
            "phishing_count": total_phishing,
            "legitimate_count": total_legitimate,
            "phishing_rate": total_phishing / total_rows if total_rows else 0.0,
            "legitimate_rate": total_legitimate / total_rows if total_rows else 0.0,
            "unique_domains": total_domains,
        },
        "splits": split_stats,
        "domain_overlaps": domain_overlaps,
        "index_overlaps": index_overlaps,
    }


def format_split_summary(summary: dict[str, Any]) -> str:
    """Render a readable report of split counts, class balance, and domain-overlap checks."""
    lines = [
        "=== Domain-Grouped Split Summary ===",
        (
            f"{'split':12s} {'rows':>9s} {'share':>8s} "
            f"{'phish(1)':>10s} {'legit(0)':>10s} {'phish_rate':>11s} {'domains':>10s}"
        ),
    ]
    for name, st in summary["splits"].items():
        lines.append(
            f"{name:12s} {st['rows']:9d} {st['row_share']:7.2%} "
            f"{st['phishing_count']:10d} {st['legitimate_count']:10d} "
            f"{st['phishing_rate']:10.2%} {st['unique_domains']:10d}"
        )

    tot = summary["total"]
    lines.append("-" * 76)
    lines.append(
        f"{'total':12s} {tot['rows']:9d} {1.0:7.2%} "
        f"{tot['phishing_count']:10d} {tot['legitimate_count']:10d} "
        f"{tot['phishing_rate']:10.2%} {tot['unique_domains']:10d}"
    )

    lines.append("")
    lines.append("=== Domain & Index Overlap Checks ===")
    for pair_key, overlap in summary["domain_overlaps"].items():
        left, right = pair_key.split("__vs__")
        idx_overlap = summary["index_overlaps"][pair_key]
        lines.append(
            f"  {left} ∩ {right}: shared_domains={overlap}, shared_rows={idx_overlap}"
        )

    return "\n".join(lines)
