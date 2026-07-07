"""Telemetry anomaly detection API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.deps import get_telemetry_service
from app.api.schemas.telemetry import TelemetryDetectRequest, TelemetryDetectResponse
from services.telemetry_service import TelemetryService

router = APIRouter(prefix="/api/v1", tags=["telemetry"])


@router.post(
    "/detect",
    response_model=TelemetryDetectResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect telemetry anomalies",
    response_description="Reconstruction error, threshold, and anomaly flag",
)
async def detect_anomaly(
    payload: TelemetryDetectRequest,
    service: Annotated[TelemetryService, Depends(get_telemetry_service)],
) -> TelemetryDetectResponse:
    """Ingest a live telemetry sample and run ONNX autoencoder inference.

    If reconstruction error exceeds the dynamic threshold, an anomaly alert
    is published to the mock pub/sub queue (Redis in production).
    """
    return await service.process_live_telemetry(payload)
