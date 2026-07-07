"""Shared telemetry feature definitions for training and inference."""

# Numerical channels consumed by the autoencoder (Layer 2).
TELEMETRY_FEATURE_COLUMNS: list[str] = [
    "Speed",
    "RPM",
    "nGear",
    "Throttle",
    "Brake",
    "DRS",
]
