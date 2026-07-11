# AI Phishing Detector

A modern, enterprise-grade AI-powered email phishing detector. The application evaluates incoming email text against weighted keyword heuristics, performs deep URL safety analysis, and leverages state-of-the-art Large Language Models (LLM) via Hugging Face to evaluate semantic risks. Scan history is logged inside a PostgreSQL database.

---

## Architecture Overview
*   **Frontend**: Responsive light-themed UI dashboard (`frontend/index.html` & `frontend/script.js`).
*   **Backend**: Flask API server (`backend/app.py` & blueprint routes).
*   **AI Engine**: Hugging Face Inference Providers API (`meta-llama/Llama-3.1-8B-Instruct`).
*   **Database**: PostgreSQL (`phishing_db`) for audit trails and scans persistent logging.
*   **Dockerization**: Multi-container stack managed via Docker Compose.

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
