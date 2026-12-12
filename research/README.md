# Phishing Detector v2 — Probabilistic Calibration & Domain-Grouped Evaluation (`research/`)

Reproducible research pipeline and interactive dashboard investigating **well-calibrated phishing risk estimation**, **leakage-free domain-grouped evaluation**, and **cross-corpus distribution shift** across multiple public phishing datasets.

---

## 1. Research Motivation & Problem Statement

In security-critical ML systems (such as email and URL phishing triage), raw classifier scores are often treated directly as risk probabilities even though:

1. **Entity & platform leakage inflates naive splits:** Row-level random splits place multiple URLs from the same registrable domain or shared hosting provider (e.g., `*.firebaseapp.com`, `*.web.app`, `*.repl.co`) into both training and test sets, causing models to memorize domain artifacts rather than generalizable structure.
2. **Dataset-derived proxy leakage:** Benchmark datasets frequently include corpus-level target-derived scores (such as `URLSimilarityIndex`, which is `100.0` for every legitimate URL in UCI PhiUSIIL, or corpus-computed `TLDLegitimateProb` / `URLCharProb`).
3. **Uncalibrated confidence under domain shift:** Even high-AUC classifiers can emit overconfident probabilities, degrading downstream risk thresholds and cost-sensitive decision making.

This project addresses these failure modes through **strict offline string processing**, **registrable-domain grouping**, **automated leakage exclusion**, and **post-hoc probability calibration evaluated via proper scoring rules**.

---

## 2. End-to-End 3-Phase Experimental Workflow

```text
Raw CSV Dataset
   │
   ├─► [Offline Leakage Audit]
   │      • Treat URLs strictly as offline strings (zero HTTP/DNS/WHOIS calls)
   │      • Extract registrable domain (eTLD+1, IP fallback) via bundled PSL
   │      • Exclude identifiers (URL, Domain, TLD, FILENAME, Title)
   │        and dataset-derived probabilities (URLSimilarityIndex, TLDLegitimateProb, URLCharProb)
   │
   ├─► [Phase 1: Domain-Grouped Split & Baseline Fit]  (run_phase1.py)
   │      • StratifiedGroupKFold(n_splits=5) grouped by registrable_domain
   │      • Disjoint 60% train / 20% calibration / 20% test (0 shared domains)
   │      • Fit StandardScaler + LogisticRegression on train split ONLY
   │      • Lock test split (test_evaluated = false)
   │
   ├─► [Phase 2: Unbiased Calibration Selection]       (run_phase2.py)
   │      • Freeze Phase 1 pipeline (FrozenEstimator)
   │      • 5-fold domain-grouped CV inside calibration split comparing:
   │        uncalibrated | temperature scaling | Platt sigmoid | isotonic regression
   │      • Select winner by lowest CV log-loss (tie-break: Brier, ECE)
   │      • Fit winning calibrator on full calibration split (test stays locked)
   │
   └─► [Phase 3: Single-Shot Held-Out Evaluation]      (run_phase3.py)
          • Assert 0 shared domains between (train ∪ calibration) and test
          • Evaluate uncalibrated vs. calibrated probabilities once on held-out test
          • Report Log-Loss, Brier Score, ECE/MCE, ROC-AUC, PR-AUC, Confusion Matrix
```

### Additional Research Extensions
- **Multi-Dataset Benchmark Suite (`run_benchmarks.py`):** Applies the exact same 3-phase protocol across three independent phishing benchmarks to test whether calibration gains and optimal calibrator choice generalize across corpora.
- **Zero-Shot Cross-Corpus URL Transfer (`url_lexical.py`):** Extracts 20 strictly offline lexical URL features (lengths, character ratios, entropy, subdomain count, IP/HTTPS indicators), trains & temperature-calibrates on PhiUSIIL, and evaluates out-of-distribution transfer onto external Hannousse URLs.
- **Interactive Visualization Lab (`dashboard.py`):** Native Streamlit dashboard presenting dataset comparisons, leakage audits, reliability diagrams, threshold-responsive confusion matrices, feature weights, and a live offline URL scanner.

---

## 3. Probabilistic ML Methodology

- **Base Classifier:** Standardized binary Logistic Regression (`StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42)`), fit via L2-regularized maximum likelihood to estimate $P(\text{is\_phishing} = 1 \mid x) = \sigma(w^\top x + b)$.
- **Post-Hoc Calibrators:**
  - **Temperature Scaling (`method="temperature"`):** Single-parameter monotonic rescaling of frozen logits minimizing negative log-likelihood (in scikit-learn binary mode, 1D `decision_function` scores $z$ map to $(-z, z)$ under $\text{softmax}(\beta(-z, z)) = \sigma(2\beta z)$, giving effective binary temperature $T_{\text{eff}} = 1 / (2\beta)$).
  - **Platt / Sigmoid Scaling (`method="sigmoid"`):** Two-parameter logistic recalibration $\sigma(a z + b)$.
  - **Isotonic Regression (`method="isotonic"`):** Non-parametric monotonic piecewise-constant probability mapping minimizing squared probability error.
- **Evaluation Metrics:**
  - **Proper Scoring Rules:** Binary **Log-Loss** (primary selection criterion) and **Brier Score**.
  - **Calibration Error:** **Expected Calibration Error (ECE)** and **Maximum Calibration Error (MCE)** across 10 equal-width probability bins, plus **Reliability Diagrams**.
  - **Ranking & Classification:** **ROC-AUC**, **PR-AUC**, Accuracy, Precision, Recall, and F1.

---

## 4. Empirical Results Across Datasets

### Held-Out Test Calibration Summary (`60% train / 20% calibration / 20% test`)

| Dataset | Rows | Features | Grouping | Selected Calibrator | Log-Loss (Uncal → Cal) | ECE (Uncal → Cal) | Test ROC-AUC |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| **UCI PhiUSIIL** | 235,795 | 47 | `registrable_domain` | `temperature` ($T_{\text{eff}} = 0.6669$) | `0.002361 → 0.002247` | `0.000617 → 0.000287` (`-53.5%`) | `0.999980` |
| **Hannousse (2021)** | 11,430 | 87 | `registrable_domain` | `uncalibrated` | `0.300077 → 0.300077` | `0.038505 → 0.038505` | `0.953433` |
| **Vrbančič (Full)** | 88,647 | 111 | `stratified_rows` | `isotonic` | `0.175831 → 0.171266` | `0.014173 → 0.004661` (`-67.1%`) | `0.979586` |

### Key Scientific Takeaways
- **No single calibrator dominates every regime:** Parametric temperature scaling improved proper scoring and cut ECE by `53.5%` on PhiUSIIL; non-parametric isotonic regression cut ECE by `67.1%` on Vrbančič; domain-grouped CV on Hannousse correctly rejected isotonic regression (which overfit on CV) and kept the uncalibrated model.
- **Cross-corpus distribution shift:** The 20-feature offline URL-only model trained on PhiUSIIL achieved `0.9954` ROC-AUC (`0.9942` accuracy) on unseen PhiUSIIL domains, but dropped to `0.6519` ROC-AUC (`0.4990` accuracy) zero-shot on external Hannousse URLs due to shifted URL/HTTPS conventions — demonstrating why out-of-distribution deployment requires target-domain recalibration rather than trusting source probabilities.

---

## 5. Directory Structure

```text
research/
├── .streamlit/config.toml           # Native light theme + dark-slate sidebar styling
├── artifacts/
│   ├── benchmarks/<dataset>/report.json
│   └── url_lexical/                 # Cached offline URL lexical model & transfer metrics
├── phishing_v2/
│   ├── domains.py                   # Offline eTLD+1 extraction via bundled PSL
│   ├── dataset.py                   # PhiUSIIL loader, target mapping & leakage exclusions
│   ├── splits.py                    # StratifiedGroupKFold splitting & 0-overlap assertions
│   ├── phase1.py                    # Train-only standardized Logistic Regression
│   ├── calibration.py               # Proper scoring rules, ECE/MCE & CV calibrator comparison
│   ├── phase2.py                    # Calibration split fitting (test stays locked)
│   ├── phase3.py                    # Final single-shot held-out test evaluation
│   ├── benchmarks.py                # Multi-dataset & custom CSV 3-phase runner
│   └── url_lexical.py               # 20-feature offline URL transfer & live scanner
├── tests/                           # Automated unit tests (11 tests across Phases 1–3 & UI logic)
├── dashboard.py                     # 5-page interactive Streamlit dashboard
├── run_phase1.py                    # Phase 1 CLI entrypoint
├── run_phase2.py                    # Phase 2 CLI entrypoint
├── run_phase3.py                    # Phase 3 CLI entrypoint
├── run_benchmarks.py                # Multi-dataset & URL transfer benchmark runner
└── requirements.txt                 # Research & dashboard dependencies
```

---

## 6. How to Run

From the repository root:

```powershell
# Install research dependencies
pip install -r research/requirements.txt

# 1. Run Phase 1–3 sequentially on UCI PhiUSIIL (downloads CSV on first run)
python research/run_phase1.py --download
python research/run_phase2.py
python research/run_phase3.py

# 2. Or run all 3 dataset benchmarks + offline URL transfer at once
python research/run_benchmarks.py --download

# 3. Run all automated unit tests
python -m unittest discover -s research/tests -p "test_*.py" -v

# 4. Launch the interactive Streamlit dashboard
streamlit run research/dashboard.py
```

### Datasets Included (stored locally in `research/data/`, gitignored)
1. **UCI PhiUSIIL (`PhiUSIIL_Phishing_URL_Dataset.csv`):** UCI ML Repository ID 967 (`235,795` URLs, `47` retained offline features, `175,509` registrable domains). Raw `label` (`1=legitimate, 0=phishing`) is mapped to `is_phishing = (label == 0)`.
2. **Hannousse & Yahiouche 2021 (`hannousse_dataset_phishing.csv`):** `11,430` URLs (`87` numeric features + `url`, `6,634` registrable domains).
3. **Vrbančič Phishing Websites Full (`vrbancic_dataset_full.csv`):** `88,647` samples (`111` numeric features, stratified split).
