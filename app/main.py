"""FastAPI application entry point for the F1 Telemetry platform.

Layer 1 — API Gateway
---------------------
Exposes REST endpoints for telemetry ingestion, anomaly alerts, and
cognitive-layer queries. Additional routers are registered here as each
layer is implemented.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import bootstrap_services, shutdown_services
from app.api.routes import detect, health, recommendations
from config.settings import Settings, get_settings
from observability import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle events."""
    settings: Settings = get_settings()
    setup_logging(debug=settings.debug)
    settings.ensure_directories()

    logger.info(
        "application_startup",
        app_name=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
    )

    telemetry_service, race_engineer_agent = await bootstrap_services()
    app.state.telemetry_service = telemetry_service
    app.state.race_engineer_agent = race_engineer_agent
    race_engineer_agent.start()
    logger.info(
        "telemetry_service_ready",
        redis_available=telemetry_service.publisher.redis_available,
    )
    logger.info("race_engineer_agent_started")

    yield

    await shutdown_services()
    logger.info("application_shutdown", app_name=settings.app_name)


def create_app() -> FastAPI:
    """Application factory — used by uvicorn and test clients."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Enterprise F1 telemetry ingestion, anomaly detection, "
            "and AI-driven predictive maintenance."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Layer routers (expand as layers are built) ---
    application.include_router(health.router)
    application.include_router(detect.router)
    application.include_router(recommendations.router)

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=_settings.api_host,
        port=_settings.api_port,
        reload=_settings.debug,
    )
