"""FastAPI dependency injection providers."""

from fastapi import Request

from agents.race_engineer_agent import RaceEngineerAgent
from services.alert_publisher import AlertPublisher
from services.telemetry_service import TelemetryService

_alert_publisher: AlertPublisher | None = None
_telemetry_service: TelemetryService | None = None
_race_engineer_agent: RaceEngineerAgent | None = None


async def bootstrap_services() -> tuple[TelemetryService, RaceEngineerAgent]:
    """Initialize Redis, telemetry service, and race engineer agent."""
    global _alert_publisher, _telemetry_service, _race_engineer_agent

    _alert_publisher = AlertPublisher()
    await _alert_publisher.connect()

    _telemetry_service = TelemetryService(publisher=_alert_publisher)
    _race_engineer_agent = RaceEngineerAgent(publisher=_alert_publisher)
    await _race_engineer_agent.hydrate_store()
    return _telemetry_service, _race_engineer_agent


async def shutdown_services() -> None:
    """Gracefully stop the agent and close Redis connections."""
    global _alert_publisher, _race_engineer_agent

    if _race_engineer_agent is not None:
        await _race_engineer_agent.stop()
        _race_engineer_agent = None

    if _alert_publisher is not None:
        await _alert_publisher.close()
        _alert_publisher = None


def get_telemetry_service(request: Request) -> TelemetryService:
    """Return the singleton ``TelemetryService`` via application state."""
    if hasattr(request.app.state, "telemetry_service"):
        return request.app.state.telemetry_service
    if _telemetry_service is not None:
        return _telemetry_service
    raise RuntimeError("TelemetryService not initialized — lifespan has not run.")


def get_race_engineer_agent(request: Request) -> RaceEngineerAgent:
    """Return the singleton ``RaceEngineerAgent`` via application state."""
    if hasattr(request.app.state, "race_engineer_agent"):
        return request.app.state.race_engineer_agent
    if _race_engineer_agent is not None:
        return _race_engineer_agent
    raise RuntimeError("RaceEngineerAgent not initialized — lifespan has not run.")
