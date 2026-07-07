# F1 Telemetry & Predictive Maintenance

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Ollama](https://img.shields.io/badge/Ollama-Phi--3-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M4_Metal-000000?logo=apple&logoColor=white)](https://developer.apple.com/metal/)

**Enterprise-grade Edge AI platform for real-time F1 telemetry ingestion, ONNX anomaly detection, and offline cognitive RAG — running 100% locally on Apple Silicon.**

---

## Core Architecture Statement

This platform is an **ultra-high-performance Edge AI showcase** engineered for **zero-latency, fully offline inference** on **Apple Silicon M4** hardware. It ingests high-velocity IoT-style telemetry from the **entire 2024 Formula 1 season (~15 million qualifying samples)**, detects anomalies via a PyTorch-trained autoencoder exported to **ONNX Runtime**, and triggers a **Race Engineer RAG agent** powered by **Ollama Phi-3** — all without a single cloud API call.

Design principles:

- **Privacy by architecture** — telemetry, models, and LLM inference never leave the host.
- **Hardware-aware training** — autoencoder training uses **Apple MPS (Metal)**; Ollama leverages **native host acceleration** while Dockerized services bridge via `host.docker.internal`.
- **Event-driven decoupling** — sub-millisecond ONNX ingestion is isolated from slower cognitive RAG via **Redis pub/sub** with graceful in-memory fallback.
- **Production MLOps** — full-season ETL, metadata-driven thresholds, scaler synchronization, and containerized deployment via **Docker Compose**.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Ingestion["Layer 1 — Ingestion"]
        SIM["scripts/simulate_live_stream.py\n10 Hz HTTP POST"]
        API["FastAPI Gateway\nPOST /api/v1/detect"]
    end

    subgraph Inference["Layer 2 — ML Inference"]
        ONNX["ONNX Autoencoder\n+ MinMaxScaler"]
        META["training_metadata.json\nDynamic Threshold"]
    end

    subgraph Services["Layer 3 — Services"]
        TS["TelemetryService"]
        REDIS["Redis Pub/Sub\nanomaly_alerts"]
        FB["Async Fallback Queue"]
    end

    subgraph Cognitive["Layer 4 — Cognitive RAG"]
        AGENT["RaceEngineerAgent"]
        RAG["F1KnowledgeBase\nmock_f1_manual.txt"]
        OLLAMA["Ollama Phi-3\nhost.docker.internal"]
    end

    subgraph Presentation["Layer 8 — UI"]
        ST["Streamlit Dashboard\nRace Engineer Radio"]
    end

    SIM -->|live telemetry| API
    API --> TS
    TS --> ONNX
    META --> ONNX
    TS -->|anomaly| REDIS
    TS -.->|fallback| FB
    REDIS --> AGENT
    FB --> AGENT
    AGENT --> RAG
    AGENT --> OLLAMA
    AGENT -->|recommendations| API
    ST -->|poll /recommendations/latest| API
    ST -->|trigger anomalies| API
```

```mermaid
sequenceDiagram
    participant Car as Live Simulator
    participant API as FastAPI
    participant ONNX as ONNX Detector
    participant Redis as Redis / Queue
    participant Agent as Race Engineer Agent
    participant Ollama as Ollama Phi-3 (Host)
    participant UI as Streamlit UI

    Car->>API: POST /api/v1/detect (10 Hz)
    API->>ONNX: Scale + reconstruct (MSE)
    ONNX-->>API: is_anomaly, threshold
    API->>Redis: Publish AnomalyAlert
    Redis->>Agent: Subscribe alert
    Agent->>Agent: RAG retrieve rules
    Agent->>Ollama: Async chat (Phi-3)
    Ollama-->>Agent: Radio transmission
    Agent-->>API: Store recommendation
    UI->>API: GET /recommendations/latest
    API-->>UI: Live Race Engineer feed
```

---

## Project Structure

```
F1/
├── app/                        # Layer 1 — API Gateway (FastAPI)
│   ├── main.py                 # Application factory, lifespan, routers
│   └── api/
│       ├── routes/             # /detect, /recommendations, /health
│       └── schemas/            # Strict Pydantic request/response models
│
├── components/                 # Layer 2 — ML Inference (ONNX)
│   ├── anomaly_detector.py     # ONNX Runtime + dynamic threshold
│   └── model_metadata.py       # Metadata loader (threshold, features)
│
├── services/                   # Layer 3 — Business Logic
│   ├── telemetry_service.py    # Orchestrates detect + alert publish
│   ├── alert_publisher.py      # Redis pub/sub + fallback queue
│   └── recommendation_store.py # Last-N recommendation cache
│
├── agents/                     # Layer 4 — Cognitive / RAG
│   ├── race_engineer_agent.py  # Ollama Phi-3 Race Engineer agent
│   └── knowledge_base.py       # Lightweight RAG over F1 manual
│
├── observability/              # Layer 5 — Logging & Timing
│   ├── logger.py               # Structlog JSON logging
│   └── timing.py               # @timed execution decorators
│
├── data/                       # Layer 6 — Data & Schemas
│   ├── raw/                    # 2024 season parquet (15M+ rows)
│   ├── mock_f1_manual.txt      # RAG troubleshooting knowledge base
│   └── inference_examples.py   # Validated Swagger / UI test payloads
│
├── scripts/                    # Layer 7 — ETL & Training
│   ├── extract_telemetry.py    # Single-event FastF1 extraction
│   ├── extract_full_season.py  # Full 2024 season bulk ETL
│   ├── train_autoencoder.py    # MPS training → ONNX export
│   └── simulate_live_stream.py # 10 Hz live telemetry simulator
│
├── frontend/                   # Layer 8 — Streamlit Dashboard
│   └── dashboard.py            # Race Engineer Radio + anomaly triggers
│
├── config/                     # Layer 9 — Configuration
│   └── settings.py             # pydantic-settings (Redis, Ollama, paths)
│
├── models/                     # Trained artifacts (baked into Docker image)
│   ├── autoencoder.onnx
│   ├── scaler.pkl
│   └── training_metadata.json
│
├── Dockerfile                  # Shared image (API + Streamlit)
├── docker-compose.yml          # redis + api + frontend
└── requirements.txt
```

---

## Quick Start

### Prerequisites

| Tool | Purpose |
|------|---------|
| **Docker Desktop** | Container orchestration |
| **Ollama** (native on Mac) | Local Phi-3 inference with Metal acceleration |
| **Trained models** | `models/autoencoder.onnx`, `scaler.pkl`, `training_metadata.json` |

### 1. Start Ollama on the host (Apple Silicon)

```bash
ollama serve
ollama pull phi3
```

Keep Ollama running **natively on macOS** so Phi-3 uses Metal / Neural Engine acceleration. The Dockerized API reaches it via `host.docker.internal:11434`.

### 2. Launch the full stack

```bash
git clone <your-repo-url>
cd F1
docker compose up --build
```

| Service | URL |
|---------|-----|
| **API / Swagger** | http://localhost:8000/docs |
| **Streamlit Dashboard** | http://localhost:8501 |
| **Redis** | localhost:6379 |

### 3. Simulate live telemetry from the 2024 season

With the API running (Docker or local uvicorn):

```bash
source .venv/bin/activate
python -m scripts.simulate_live_stream
```

Streams a random driver's qualifying session at **10 Hz** (`POST /api/v1/detect` every 0.1 s) with structured latency logs.

Options:

```bash
python -m scripts.simulate_live_stream --interval 0.1 --max-rows 1000
python -m scripts.simulate_live_stream --api-url http://localhost:8000 --seed 42
```

### 4. Watch the Race Engineer respond

Open the **Streamlit dashboard** at http://localhost:8501 — the **Race Engineer Radio** panel polls recommendations every 2 seconds as anomalies flow through the pipeline.

---

## Local Development (without Docker)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Terminal 1 — API
uvicorn app.main:app --reload

# Terminal 2 — Dashboard
streamlit run frontend/dashboard.py

# Terminal 3 — Live simulator
python -m scripts.simulate_live_stream
```

---

## MLOps Pipeline Summary

| Stage | Command | Output |
|-------|---------|--------|
| **Extract season** | `python -m scripts.extract_full_season` | `data/raw/*_telemetry.parquet` |
| **Train model** | `python -m scripts.train_autoencoder` | `models/autoencoder.onnx`, `scaler.pkl` |
| **Deploy** | `docker compose up --build` | redis + api + frontend |
| **Stream** | `python -m scripts.simulate_live_stream` | Live 10 Hz inference |

---

## License

MIT — portfolio / educational use.
