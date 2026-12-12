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

Beyond the production email-analysis API, the [`research/`](research/README.md) module implements a rigorous, leakage-free probabilistic ML pipeline for **calibrated phishing risk estimation**:

### Workflow & Methodology
1. **Offline URL Handling & Leakage Audit (`Phase 1`):** Treats URLs strictly as offline strings (zero HTTP/DNS/WHOIS calls), extracts registrable domains (`eTLD+1`) via `tldextract`'s bundled Public Suffix List, and removes domain/text identifiers (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) and dataset-derived probability proxies (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`).
2. **Domain-Grouped Splitting (`Phase 1`):** Uses `StratifiedGroupKFold` grouped by registrable domain (`60% train / 20% calibration / 20% test`, asserting `0` domain overlap across splits) and fits a standardized Logistic Regression baseline on `train` only while keeping `test` locked.
3. **Unbiased Calibration Selection (`Phase 2`):** Runs 5-fold domain-grouped CV inside `calibration` to compare `uncalibrated`, `temperature` scaling, `sigmoid` (Platt) scaling, and `isotonic` regression using proper scoring rules (**Log-Loss**, **Brier Score**) and **ECE / MCE**.
4. **Final Held-Out Evaluation (`Phase 3`):** Evaluates the frozen baseline and winning calibrator once on the held-out `test` split.
5. **Multi-Corpus Benchmarks, Cross-Corpus Shift & Dashboard:** Benchmarks the 3-phase pipeline across **UCI PhiUSIIL** (`235,795` rows), **Hannousse 2021** (`11,430` rows), and **Vrbančič** (`88,647` rows), evaluates zero-shot transfer of a 20-feature offline URL lexical model across corpora, and visualizes all diagnostics in a Streamlit dashboard.

| Dataset | Grouping | Selected Calibrator | Test Log-Loss (Uncal → Cal) | Test ECE (Uncal → Cal) | Test ROC-AUC |
| --- | --- | --- | --- | --- | ---: |
| **UCI PhiUSIIL** | `registrable_domain` | `temperature` | `0.002361 → 0.002247` | `0.000617 → 0.000287` | `0.999980` |
| **Hannousse (2021)** | `registrable_domain` | `uncalibrated` | `0.300077 → 0.300077` | `0.038505 → 0.038505` | `0.953433` |
| **Vrbančič (Full)** | `stratified_rows` | `isotonic` | `0.175831 → 0.171266` | `0.014173 → 0.004661` | `0.979586` |

### Quickstart (Research Pipeline & Dashboard)
```powershell
pip install -r research/requirements.txt
python -m unittest discover -s research/tests -p "test_*.py" -v
streamlit run research/dashboard.py
```

See [`research/README.md`](research/README.md) for CLI entrypoints (`run_phase1.py`, `run_phase2.py`, `run_phase3.py`, `run_benchmarks.py`) and cross-corpus distribution shift findings.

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
