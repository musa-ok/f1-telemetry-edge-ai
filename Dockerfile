# Production image for F1 Telemetry API and Streamlit dashboard.
# Override CMD in docker-compose to run either service from the same image.
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime libs for onnxruntime, pyarrow, and scikit-learn.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app/ ./app/
COPY agents/ ./agents/
COPY components/ ./components/
COPY config/ ./config/
COPY data/ ./data/
COPY frontend/ ./frontend/
COPY models/ ./models/
COPY observability/ ./observability/
COPY services/ ./services/
COPY scripts/ ./scripts/

EXPOSE 8000 8501

# Default: FastAPI gateway (override for Streamlit in compose).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
