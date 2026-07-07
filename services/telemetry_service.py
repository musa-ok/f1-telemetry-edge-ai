"""Telemetry orchestration service (Layer 3).

Loads the ONNX ``AnomalyDetector`` once at startup, processes live
telemetry samples, and publishes anomaly alerts via Redis pub/sub
with an in-memory fallback when Redis is unavailable.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

from app.api.schemas.telemetry import (
    AnomalyAlertResponse,
    TelemetryDetectRequest,
    TelemetryDetectResponse,
)
from components.anomaly_detector import AnomalyDetector, AnomalyResult
from observability import get_logger, timed
from services.alert_publisher import AlertPublisher, AnomalyAlert

logger = get_logger(__name__)


class TelemetryService:
    """Orchestrates live telemetry ingestion and anomaly detection.

    The ``AnomalyDetector`` (ONNX + scaler) is loaded exactly once per
    process and reused for every request.

    Args:
        detector: Optional pre-built detector (useful for testing).
        publisher: Shared alert publisher (Redis + fallback queue).
    """

    def __init__(
        self,
        detector: AnomalyDetector | None = None,
        publisher: AlertPublisher | None = None,
    ) -> None:
        self._detector = detector or AnomalyDetector()
        self._publisher = publisher or AlertPublisher()
        meta = self._detector.metadata
        logger.info(
            "telemetry_service_initialized",
            baseline_threshold=self._detector.baseline_threshold,
            threshold_percentile=meta.threshold_percentile,
            metadata_path=str(meta.source_path),
            feature_columns=self._detector.feature_columns,
            redis_available=self._publisher.redis_available,
        )

    @property
    def detector(self) -> AnomalyDetector:
        """Return the singleton ONNX detector instance."""
        return self._detector

    @property
    def publisher(self) -> AlertPublisher:
        """Return the shared anomaly alert publisher."""
        return self._publisher

    @timed("detect_anomaly_inference")
    def _run_detection(self, features: dict[str, float]) -> AnomalyResult:
        """Run synchronous ONNX inference (CPU-bound)."""
        return self._detector.detect_anomaly(features)

    async def _publish_anomaly_alert(
        self,
        payload: TelemetryDetectRequest,
        result: AnomalyResult,
    ) -> str:
        """Publish an anomaly alert to Redis or the fallback queue."""
        alert_id = str(uuid.uuid4())
        alert = AnomalyAlert(
            alert_id=alert_id,
            published_at=datetime.now(UTC),
            driver=payload.driver,
            session=payload.session,
            reconstruction_error=result.reconstruction_error,
            threshold=result.threshold,
            features=result.features,
        )
        await self._publisher.publish(alert)
        return alert_id

    @timed("process_live_telemetry")
    async def process_live_telemetry(
        self,
        payload: TelemetryDetectRequest,
    ) -> TelemetryDetectResponse:
        """Process a live telemetry sample and optionally broadcast an alert.

        ONNX inference runs in a worker thread so the async event loop
        is not blocked.

        Args:
            payload: Validated telemetry request body.

        Returns:
            Detection outcome with optional alert metadata.
        """
        features = payload.to_feature_dict()
        result = await asyncio.to_thread(self._run_detection, features)

        alert_id: str | None = None
        if result.is_anomaly:
            alert_id = await self._publish_anomaly_alert(payload, result)

        response = TelemetryDetectResponse(
            is_anomaly=result.is_anomaly,
            reconstruction_error=result.reconstruction_error,
            threshold=result.threshold,
            features=result.features,
            alert_published=result.is_anomaly,
            alert_id=alert_id,
        )

        logger.info(
            "telemetry_processed",
            is_anomaly=result.is_anomaly,
            reconstruction_error=round(result.reconstruction_error, 8),
            threshold=round(result.threshold, 8),
            driver=payload.driver,
            session=payload.session,
            alert_id=alert_id,
        )
        return response

    async def drain_alerts(self, max_items: int = 100) -> list[AnomalyAlertResponse]:
        """Drain up to ``max_items`` alerts from the fallback queue (debug/testing)."""
        alerts: list[AnomalyAlertResponse] = []
        queue = self._publisher.fallback_queue
        for _ in range(min(max_items, queue.qsize())):
            alert = await queue.get()
            alerts.append(
                AnomalyAlertResponse(
                    alert_id=alert.alert_id,
                    published_at=alert.published_at,
                    driver=alert.driver,
                    session=alert.session,
                    reconstruction_error=alert.reconstruction_error,
                    threshold=alert.threshold,
                    features=alert.features,
                )
            )
        return alerts
