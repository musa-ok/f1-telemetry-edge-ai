"""Strict Pydantic schemas for telemetry anomaly detection."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from data.inference_examples import SWAGGER_ANOMALY_EXAMPLE


class TelemetryDetectRequest(BaseModel):
    """Incoming live telemetry sample for anomaly detection.

    All six model features are required. Optional metadata fields are
    forwarded in anomaly alerts but excluded from ONNX inference.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={
            "example": SWAGGER_ANOMALY_EXAMPLE,
        },
    )

    Speed: float = Field(..., ge=0.0, le=400.0, description="Car speed in km/h")
    RPM: float = Field(..., ge=0.0, le=15_000.0, description="Engine RPM")
    nGear: int = Field(..., ge=0, le=8, description="Current gear (0 = neutral)")
    Throttle: float = Field(
        ..., ge=0.0, le=100.0, description="Throttle position (0–100 %)"
    )
    Brake: float = Field(..., ge=0.0, le=100.0, description="Brake pressure (0–100 %)")
    DRS: int = Field(..., ge=0, le=1, description="DRS status (0 = off, 1 = on)")

    driver: str | None = Field(
        default=None, max_length=3, description="Three-letter driver code"
    )
    session: str | None = Field(
        default=None, max_length=8, description="Session identifier (R, Q, FP1, …)"
    )

    def to_feature_dict(self) -> dict[str, float]:
        """Return only the numerical features required by the autoencoder."""
        return {
            "Speed": float(self.Speed),
            "RPM": float(self.RPM),
            "nGear": float(self.nGear),
            "Throttle": float(self.Throttle),
            "Brake": float(self.Brake),
            "DRS": float(self.DRS),
        }


class AnomalyAlertResponse(BaseModel):
    """Published anomaly alert payload (mock pub/sub for now)."""

    alert_id: str
    published_at: datetime
    driver: str | None
    session: str | None
    reconstruction_error: float
    threshold: float
    features: dict[str, float]


class TelemetryDetectResponse(BaseModel):
    """API response for a single anomaly-detection call."""

    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    features: dict[str, float]
    processed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    alert_published: bool = False
    alert_id: str | None = None
