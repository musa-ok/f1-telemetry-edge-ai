"""Validated telemetry examples for Swagger and the Streamlit dashboard.

Values are tuned against the full-season 2024 qualifying autoencoder
(~15M rows) so anomaly scenarios reliably exceed the metadata threshold.
"""

from __future__ import annotations

from typing import Any

# Typical in-range qualifying sample (may still flag depending on dynamic history).
NORMAL_TELEMETRY_EXAMPLE: dict[str, Any] = {
    "Speed": 312.0,
    "RPM": 11350.0,
    "nGear": 8,
    "Throttle": 100.0,
    "Brake": 0.0,
    "DRS": 1,
    "driver": "VER",
    "session": "Q",
}

# Physically inconsistent combinations that exceed the full-season threshold.
ANOMALY_TELEMETRY_EXAMPLES: list[dict[str, Any]] = [
    {
        "label": "Clutch Slip",
        "icon": "🔴",
        "payload": {
            "Speed": 118.0,
            "RPM": 13650.0,
            "nGear": 4,
            "Throttle": 94.0,
            "Brake": 0.0,
            "DRS": 1,
            "driver": "VER",
            "session": "Q",
        },
    },
    {
        "label": "Brake Overheat",
        "icon": "🟡",
        "payload": {
            "Speed": 298.0,
            "RPM": 10950.0,
            "nGear": 7,
            "Throttle": 0.0,
            "Brake": 100.0,
            "DRS": 0,
            "driver": "LEC",
            "session": "Q",
        },
    },
    {
        "label": "Engine Overspeed",
        "icon": "🔴",
        "payload": {
            "Speed": 130.0,
            "RPM": 14500.0,
            "nGear": 1,
            "Throttle": 100.0,
            "Brake": 0.0,
            "DRS": 1,
            "driver": "NOR",
            "session": "Q",
        },
    },
    {
        "label": "Sensor Fault",
        "icon": "🔴",
        "payload": {
            "Speed": 42.0,
            "RPM": 14800.0,
            "nGear": 1,
            "Throttle": 100.0,
            "Brake": 100.0,
            "DRS": 1,
            "driver": "HAM",
            "session": "Q",
        },
    },
]

# Default Swagger / OpenAPI example — known anomaly for demo reliability.
SWAGGER_ANOMALY_EXAMPLE: dict[str, Any] = ANOMALY_TELEMETRY_EXAMPLES[0]["payload"]
