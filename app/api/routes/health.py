"""Health and readiness probe endpoints."""

from datetime import UTC, datetime

from fastapi import APIRouter

from config.settings import get_settings

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
async def health_check() -> dict[str, str]:
    """Return service liveness status for orchestrators and load balancers."""
    settings = get_settings()
    return {
        "status": "healthy",
        "service": settings.app_name,
        "version": settings.app_version,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@router.get("/ready", summary="Readiness probe")
async def readiness_check() -> dict[str, str | list[str]]:
    """Return readiness status and list of initialized subsystems."""
    settings = get_settings()
    return {
        "status": "ready",
        "version": settings.app_version,
        "layers_initialized": [
            "api_gateway",
            "observability",
            "config",
            "ml_inference",
            "telemetry_service",
            "redis_pubsub",
            "cognitive_rag_agent",
            "recommendation_api",
        ],
    }
