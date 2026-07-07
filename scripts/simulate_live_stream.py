"""Real-time F1 telemetry streaming simulator.

Replays 2024 season qualifying telemetry from ``data/raw/`` parquet files
and POSTs each sample to the live anomaly-detection API, simulating a car
streaming data from the track at 10 Hz.

Usage
-----
    python -m scripts.simulate_live_stream
    python -m scripts.simulate_live_stream --interval 0.1 --max-rows 500
    python -m scripts.simulate_live_stream --api-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from observability import get_logger, setup_logging, timed

logger = get_logger(__name__)

TELEMETRY_SUFFIX = "_telemetry.parquet"
DEFAULT_INTERVAL_SECONDS = 0.1
DEFAULT_API_URL = "http://localhost:8000"
DETECT_PATH = "/api/v1/detect"


def discover_telemetry_files(raw_dir: Path) -> list[Path]:
    """Return all season telemetry parquet files under ``raw_dir``.

    Args:
        raw_dir: Directory containing ``*_telemetry.parquet`` files.

    Returns:
        Sorted list of telemetry parquet paths.

    Raises:
        FileNotFoundError: If no telemetry files are found.
    """
    files = sorted(raw_dir.glob(f"*{TELEMETRY_SUFFIX}"))
    if not files:
        raise FileNotFoundError(
            f"No telemetry parquet files matching '*{TELEMETRY_SUFFIX}' "
            f"found in {raw_dir}"
        )
    return files


@timed("load_stream_session")
def load_random_driver_session(
    raw_dir: Path,
    *,
    seed: int | None = None,
) -> tuple[pd.DataFrame, Path, str]:
    """Pick a random race file and driver, returning ordered telemetry rows.

    Args:
        raw_dir: Directory with telemetry parquet files.
        seed: Optional RNG seed for reproducibility.

    Returns:
        Tuple of (driver telemetry DataFrame, source file path, driver code).
    """
    rng = random.Random(seed)
    telemetry_files = discover_telemetry_files(raw_dir)
    source_path = rng.choice(telemetry_files)

    df = pd.read_parquet(source_path)
    if df.empty or "Driver" not in df.columns:
        raise ValueError(f"Telemetry file has no driver data: {source_path}")

    drivers = sorted(df["Driver"].dropna().unique().tolist())
    driver = rng.choice(drivers)
    driver_df = df[df["Driver"] == driver].reset_index(drop=True)

    if driver_df.empty:
        raise ValueError(f"No rows for driver {driver} in {source_path.name}")

    logger.info(
        "stream_session_selected",
        source_file=source_path.name,
        driver=driver,
        rows=len(driver_df),
        race_event=driver_df["Event"].iloc[0] if "Event" in driver_df.columns else None,
    )
    return driver_df, source_path, driver


def _coerce_brake(value: Any) -> float:
    """Convert parquet Brake (bool or float) to API percentage."""
    if isinstance(value, bool):
        return 100.0 if value else 0.0
    return float(max(0.0, min(100.0, float(value))))


def _coerce_drs(value: Any) -> int:
    """Convert parquet DRS to binary API flag (0 or 1)."""
    return 1 if float(value) >= 1.0 else 0


def _session_code(row: pd.Series) -> str:
    """Map session metadata to a short API session code."""
    if "Session" not in row or pd.isna(row["Session"]):
        return "Q"
    session = str(row["Session"]).lower()
    if "qualifying" in session:
        return "Q"
    if "race" in session:
        return "R"
    if "sprint" in session:
        return "S"
    return "Q"


def row_to_payload(row: pd.Series, driver: str) -> dict[str, Any]:
    """Map a parquet telemetry row to a ``TelemetryDetectRequest`` payload.

    Args:
        row: Single telemetry sample from FastF1 parquet.
        driver: Three-letter driver code.

    Returns:
        JSON-serializable request body for ``POST /api/v1/detect``.
    """
    return {
        "Speed": float(max(0.0, min(400.0, float(row["Speed"])))),
        "RPM": float(max(0.0, min(15_000.0, float(row["RPM"])))),
        "nGear": int(max(0, min(8, int(row["nGear"])))),
        "Throttle": float(max(0.0, min(100.0, float(row["Throttle"])))),
        "Brake": _coerce_brake(row["Brake"]),
        "DRS": _coerce_drs(row["DRS"]),
        "driver": driver,
        "session": _session_code(row),
    }


def post_telemetry(
    client: httpx.Client,
    api_url: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    """POST a telemetry sample and return the JSON body and latency in ms.

    Args:
        client: Reusable HTTP client.
        api_url: API base URL (e.g. ``http://localhost:8000``).
        payload: Telemetry detect request body.

    Returns:
        Tuple of (response JSON, round-trip latency in milliseconds).

    Raises:
        httpx.HTTPError: On network or HTTP failure.
    """
    url = f"{api_url.rstrip('/')}{DETECT_PATH}"
    start = time.perf_counter()
    response = client.post(url, json=payload)
    latency_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    return response.json(), latency_ms


@timed("simulate_live_stream")
def simulate_live_stream(
    raw_dir: Path,
    api_url: str = DEFAULT_API_URL,
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
    max_rows: int | None = None,
    seed: int | None = None,
) -> None:
    """Stream telemetry rows to the live API at a fixed interval.

    Args:
        raw_dir: Directory containing season telemetry parquet files.
        api_url: FastAPI base URL.
        interval_seconds: Delay between samples (default 0.1 s = 10 Hz).
        max_rows: Optional cap on samples to stream (default: full session).
        seed: Optional RNG seed for race/driver selection.
    """
    driver_df, source_path, driver = load_random_driver_session(
        raw_dir,
        seed=seed,
    )

    total_rows = len(driver_df) if max_rows is None else min(max_rows, len(driver_df))
    logger.info(
        "live_stream_started",
        api_url=api_url,
        interval_seconds=interval_seconds,
        total_rows=total_rows,
        source_file=source_path.name,
        driver=driver,
    )

    anomalies = 0
    errors = 0

    with httpx.Client(timeout=10.0) as client:
        for index in range(total_rows):
            row = driver_df.iloc[index]
            payload = row_to_payload(row, driver)

            try:
                result, latency_ms = post_telemetry(client, api_url, payload)
                is_anomaly = bool(result.get("is_anomaly", False))
                anomalies += int(is_anomaly)

                logger.info(
                    "telemetry_streamed",
                    index=index + 1,
                    total=total_rows,
                    driver=driver,
                    speed=round(payload["Speed"], 1),
                    rpm=round(payload["RPM"], 0),
                    gear=payload["nGear"],
                    throttle=round(payload["Throttle"], 1),
                    brake=round(payload["Brake"], 1),
                    drs=payload["DRS"],
                    is_anomaly=is_anomaly,
                    reconstruction_error=round(
                        float(result.get("reconstruction_error", 0.0)), 8
                    ),
                    threshold=round(float(result.get("threshold", 0.0)), 8),
                    latency_ms=round(latency_ms, 2),
                )
            except httpx.HTTPError as exc:
                errors += 1
                logger.error(
                    "stream_post_failed",
                    index=index + 1,
                    driver=driver,
                    error=str(exc),
                )

            if index < total_rows - 1:
                time.sleep(interval_seconds)

    logger.info(
        "live_stream_complete",
        rows_streamed=total_rows,
        anomalies_detected=anomalies,
        errors=errors,
        source_file=source_path.name,
        driver=driver,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Simulate live F1 telemetry streaming to the detect API.",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=settings.raw_data_dir,
        help="Directory containing *_telemetry.parquet files",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=DEFAULT_API_URL,
        help="FastAPI base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_SECONDS,
        help="Seconds between samples (default: 0.1)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum rows to stream (default: entire driver session)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible race/driver selection",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(debug=args.debug)

    try:
        simulate_live_stream(
            raw_dir=args.raw_data_dir,
            api_url=args.api_url,
            interval_seconds=args.interval,
            max_rows=args.max_rows,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("simulator_failed", error=str(exc))
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
