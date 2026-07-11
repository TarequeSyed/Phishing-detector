# Use an official lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables
# Prevents Python from writing pyc files to disc
ENV PYTHONDONTWRITEBYTECODE=1
# Prevents Python from buffering stdout and stderr
ENV PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /app

# Install runtime dependencies (e.g. libpq for PostgreSQL communication)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt /app/

# Install Python packages using BuildKit cache mounts for faster builds
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy the backend source files into the container
COPY backend/ /app/backend/

# Set working directory to the backend directory for correct python module resolution
WORKDIR /app/backend

# Create a non-privileged user to run the app for production-ready security
RUN useradd -u 8888 appuser && chown -R appuser /app
USER appuser

# Expose the port the Flask app runs on
EXPOSE 5000

# Run init_db.py to create DB tables on startup, then start the Flask application
CMD ["sh", "-c", "python init_db.py && python app.py"]
