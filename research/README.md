# Phishing Detector v2 Research — Phase 1

Offline baseline pipeline for probability calibration research on the UCI PhiUSIIL Phishing URL Dataset.

## Design Choices (Phase 1)

- **Offline URL handling**: URLs are treated strictly as offline strings. Registrable domains (`eTLD+1`, with IP/hostname fallback) are extracted via `tldextract` using its bundled Public Suffix List snapshot (`suffix_list_urls=()`, `cache_dir=None`), making zero network calls.
- **Target convention**: UCI PhiUSIIL uses `label=1` for legitimate sites and `label=0` for phishing sites. Phase 1 maps this to `is_phishing = (label == 0).astype(int)` (`1 = phishing`, `0 = legitimate`).
- **Leakage & identifier exclusions**:
  - Domain/row/text identifiers excluded from model inputs: `FILENAME`, `URL`, `Domain`, `TLD`, `Title`
  - Dataset-derived probability/similarity fields excluded from model inputs: `URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`
  - Target excluded from inputs: `label`
  - Retained model inputs: 47 numeric per-URL/per-page features.
- **Domain-grouped splitting**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by offline `registrable_domain` produces:
  - `train` (3 folds, ~60%) — used to fit the `StandardScaler + LogisticRegression` pipeline
  - `calibration` (1 fold, ~20%) — reserved for Phase 2 calibration
  - `test` (1 fold, ~20%) — locked and left unevaluated until calibration is ready

## Usage

From the repository root:

```powershell
# Phase 1: domain-grouped splits + train-only logistic regression
python research/run_phase1.py --download

# Phase 2: domain-grouped CV calibration comparison + fit on calibration split
python research/run_phase2.py

# Phase 3: final one-shot evaluation on the held-out test split
python research/run_phase3.py

# Multi-dataset benchmark (PhiUSIIL + Hannousse + Vrbancic + offline URL transfer)
python research/run_benchmarks.py --download

# Launch the interactive Streamlit dashboard (uses research/.streamlit/config.toml theme)
streamlit run research/dashboard.py
```

### Datasets Included (stored locally under `research/data/`, gitignored)
1. `PhiUSIIL_Phishing_URL_Dataset.csv` — UCI ML Repository (ID 967), 235,795 rows, 47 offline features, domain-grouped.
2. `hannousse_dataset_phishing.csv` — Hannousse & Yahiouche (2021), 11,430 rows, 87 numeric features + `url`, domain-grouped.
3. `vrbancic_dataset_full.csv` — Vrbančič (Mendeley / SoftwareX), 88,647 rows, 111 numeric features (stratified).

Run tests:

```powershell
python -m unittest discover -s research/tests -p "test_*.py" -v
```
