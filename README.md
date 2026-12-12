# AI Phishing Detector

A modern, enterprise-grade AI-powered email phishing detector. The application evaluates incoming email text against weighted keyword heuristics, performs deep URL safety analysis, and leverages state-of-the-art Large Language Models (LLM) via Hugging Face to evaluate semantic risks. Scan history is logged inside a PostgreSQL database.

---

## Architecture Overview
*   **Frontend**: Responsive light-themed UI dashboard (`frontend/index.html` & `frontend/script.js`).
*   **Backend**: Flask API server (`backend/app.py` & blueprint routes).
*   **AI Engine**: Hugging Face Inference Providers API (`meta-llama/Llama-3.1-8B-Instruct`).
*   **Database**: PostgreSQL (`phishing_db`) for audit trails and scans persistent logging.
*   **Dockerization**: Multi-container stack managed via Docker Compose.
*   **Calibration Research Lab (`research/`)**: Offline, domain-grouped probabilistic phishing calibration pipeline (`Phases 1–3`), multi-corpus benchmark suite, and interactive Streamlit dashboard.

---

## Probabilistic Calibration Research Lab (`research/`)

Beyond the production email-analysis API, the [`research/`](research/README.md) module implements a leakage-free probabilistic ML pipeline for **calibrated phishing risk estimation**, **domain-grouped evaluation**, and **cross-corpus distribution shift analysis**.

### End-to-End 3-Phase Workflow

```text
Raw CSV Dataset
   │
   ├─► [Offline Leakage Audit]
   │      • Treat URLs strictly as offline strings (zero HTTP/DNS/WHOIS calls)
   │      • Extract registrable domain (eTLD+1, IP fallback) via bundled PSL
   │      • Exclude identifiers (URL, Domain, TLD, FILENAME, Title)
   │        and dataset-derived probabilities (URLSimilarityIndex, TLDLegitimateProb, URLCharProb)
   │
   ├─► [Phase 1: Domain-Grouped Split & Baseline Fit]  (research/run_phase1.py)
   │      • StratifiedGroupKFold(n_splits=5) grouped by registrable_domain
   │      • Disjoint 60% train / 20% calibration / 20% test (0 shared domains)
   │      • Fit StandardScaler + LogisticRegression on train split ONLY
   │      • Lock test split (test_evaluated = false)
   │
   ├─► [Phase 2: Unbiased Calibration Selection]       (research/run_phase2.py)
   │      • Freeze Phase 1 pipeline (FrozenEstimator)
   │      • 5-fold domain-grouped CV inside calibration split comparing:
   │        uncalibrated | temperature scaling | Platt sigmoid | isotonic regression
   │      • Select winner by lowest CV log-loss (tie-break: Brier, ECE)
   │      • Fit winning calibrator on full calibration split (test stays locked)
   │
   └─► [Phase 3: Single-Shot Held-Out Evaluation]      (research/run_phase3.py)
          • Assert 0 shared domains between (train ∪ calibration) and test
          • Evaluate uncalibrated vs. calibrated probabilities once on held-out test
          • Report Log-Loss, Brier Score, ECE/MCE, ROC-AUC, PR-AUC, Confusion Matrix
```

### Probabilistic ML Formulation

- **Base Classifier:** Standardized binary Logistic Regression (`StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42)`), fit via L2-regularized maximum likelihood to estimate $P(\text{is\_phishing} = 1 \mid x) = \sigma(w^\top x + b)$ from 47 leakage-free structural/content features on UCI PhiUSIIL.
- **Post-Hoc Calibrators (on frozen base logits $z$):**
  - **Temperature Scaling (`method="temperature"`):** Single-parameter monotonic rescaling minimizing negative log-likelihood; for binary 1D `decision_function` scores $z$, `scikit-learn` maps $z \to (-z, z)$ under $\text{softmax}(\beta(-z, z)) = \sigma(2\beta z)$, giving effective binary temperature $T_{\text{eff}} = 1 / (2\beta)$.
  - **Platt / Sigmoid Scaling (`method="sigmoid"`):** Two-parameter logistic recalibration $\sigma(a z + b)$.
  - **Isotonic Regression (`method="isotonic"`):** Non-parametric monotonic piecewise-constant probability mapping minimizing squared probability error.
- **Evaluation Rules:** Binary **Log-Loss** (primary CV selection criterion) and **Brier Score** (proper scoring rules), **Expected Calibration Error (ECE)** and **Maximum Calibration Error (MCE)** across 10 equal-width bins, **Reliability Diagrams**, plus **ROC-AUC** and **PR-AUC**.

### Empirical Results & Cross-Corpus Shift

| Dataset | Rows | Features | Grouping | Selected Calibrator | Test Log-Loss (Uncal → Cal) | Test ECE (Uncal → Cal) | Test ROC-AUC |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| **UCI PhiUSIIL** | 235,795 | 47 | `registrable_domain` | `temperature` ($T_{\text{eff}} = 0.6669$) | `0.002361 → 0.002247` | `0.000617 → 0.000287` (`-53.5%`) | `0.999980` |
| **Hannousse (2021)** | 11,430 | 87 | `registrable_domain` | `uncalibrated` | `0.300077 → 0.300077` | `0.038505 → 0.038505` | `0.953433` |
| **Vrbančič (Full)** | 88,647 | 111 | `stratified_rows` | `isotonic` | `0.175831 → 0.171266` | `0.014173 → 0.004661` (`-67.1%`) | `0.979586` |

- **Key takeaways:** Domain-grouped CV prevents overfitting (rejecting isotonic on Hannousse while cutting ECE by `53.5%` via temperature scaling on PhiUSIIL and `67.1%` via isotonic on Vrbančič).
- **Zero-shot cross-corpus shift (`url_lexical.py`):** A 20-feature offline URL-only model trained on PhiUSIIL achieves `0.9954` ROC-AUC (`0.9942` accuracy) on unseen PhiUSIIL domains, but drops to `0.6519` ROC-AUC (`0.4990` accuracy) on external Hannousse URLs due to shifted URL/HTTPS conventions — motivating target-domain recalibration.

### Repository Directory Tree

```text
Phishing-detector/
├── backend/                         # Flask API, heuristic/URL/LLM analyzers, PostgreSQL models
├── frontend/                        # Production dashboard (index.html, script.js)
├── research/
│   ├── .streamlit/config.toml       # Native light theme + dark-slate sidebar styling
│   ├── artifacts/
│   │   ├── benchmarks/<dataset>/report.json
│   │   └── url_lexical/             # Cached offline URL lexical model & transfer metrics
│   ├── phishing_v2/
│   │   ├── domains.py               # Offline eTLD+1 extraction via bundled PSL
│   │   ├── dataset.py               # PhiUSIIL loader, target mapping & leakage exclusions
│   │   ├── splits.py                # StratifiedGroupKFold splitting & 0-overlap assertions
│   │   ├── phase1.py                # Train-only standardized Logistic Regression
│   │   ├── calibration.py           # Proper scoring rules, ECE/MCE & CV calibrator comparison
│   │   ├── phase2.py                # Calibration split fitting (test stays locked)
│   │   ├── phase3.py                # Final single-shot held-out test evaluation
│   │   ├── benchmarks.py            # Multi-dataset & custom CSV 3-phase runner
│   │   └── url_lexical.py           # 20-feature offline URL transfer & live scanner
│   ├── tests/                       # 11 automated unit tests across Phases 1–3 & UI logic
│   ├── dashboard.py                 # 5-page interactive Streamlit dashboard
│   ├── run_phase1.py                # Phase 1 CLI entrypoint
│   ├── run_phase2.py                # Phase 2 CLI entrypoint
│   ├── run_phase3.py                # Phase 3 CLI entrypoint
│   ├── run_benchmarks.py            # Multi-dataset & URL transfer benchmark runner
│   ├── requirements.txt             # Research & dashboard dependencies
│   └── README.md                    # Detailed research module documentation
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

### How to Run (Research Pipeline & Dashboard)

```powershell
# Install research dependencies
pip install -r research/requirements.txt

# Run Phases 1–3 sequentially on UCI PhiUSIIL
python research/run_phase1.py --download
python research/run_phase2.py
python research/run_phase3.py

# Or run all 3 dataset benchmarks + offline URL transfer
python research/run_benchmarks.py --download

# Run all 11 automated unit tests
python -m unittest discover -s research/tests -p "test_*.py" -v

# Launch the interactive Streamlit dashboard
streamlit run research/dashboard.py
```

---

## Getting Started (Docker Compose)

### 1. Prerequisites
Ensure you have [Docker and Docker Compose](https://www.docker.com/products/docker-desktop/) installed on your machine.

### 2. Configure Environment Variables
Create a `.env` file in the root directory and insert your Hugging Face API key (matching `.env.example`):

```env
HF_API_KEY="your_hugging_face_api_key_here"
```

### 3. Build and Run the Stack
To build the images and launch the containers (Flask backend + PostgreSQL), run the following command in the root folder:

```bash
docker compose up --build
```

#### What happens on startup:
*   The `phishing_db` container starts up and sets up PostgreSQL.
*   A Docker healthcheck checks PostgreSQL status using `pg_isready`.
*   The `phishing_backend` container waits for the database to become healthy.
*   Once database is online, `phishing_backend` automatically runs `python init_db.py` to initialize SQL tables, then starts the Flask application on port `5000`.

### 4. Open the Application
Once the stack is running:
1.  Open the [frontend/index.html](frontend/index.html) file directly in your web browser.
2.  Input a suspicious email and click **Run Analysis** to check scores, slider visual status, and AI forensics.

---

## Helpful Commands

### View Logs
To view the output logs of both containers:
```bash
docker compose logs -f
```

### Restart Backend Container
To restart the Flask application container (e.g. after changes):
```bash
docker compose restart web
```

### Stop the Services
To stop running containers:
```bash
docker compose down
```

### Reset database volumes
To wipe database tables and start from a clean state:
```bash
docker compose down -v
```

---

## Troubleshooting

### Connection refused on /analyze
*   Verify that `phishing_backend` container is running: `docker compose ps`.
*   Check backend logs for startup failures: `docker compose logs web`.

### API request failed / HuggingFace model issues
*   Ensure that your `HF_API_KEY` in `.env` is correct and has the necessary permissions.
*   Check the backend logs for detailed Hugging Face Router errors.

### Database connection failures
*   The Docker setup configures networking via internal DNS names (`db:5432`). If you are trying to run the backend *locally* outside of Docker, ensure your local Postgres is running and configure `DATABASE_URL` appropriately in your local environment.
