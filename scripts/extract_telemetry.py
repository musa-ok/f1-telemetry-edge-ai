"""FastF1 telemetry extraction pipeline.

Pulls car telemetry (speed, RPM, throttle, brake, gear, DRS) and lap
metadata from the FastF1 API, then persists parquet files under
``data/raw/`` for downstream anomaly-detection training.

Usage
-----
    python -m scripts.extract_telemetry --year 2024 --event "Monaco" --session R
    python -m scripts.extract_telemetry --year 2024 --event 6 --session Q --driver VER
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import fastf1
import pandas as pd

# Ensure project root is importable when run as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from observability import get_logger, setup_logging, timed

logger = get_logger(__name__)

# Telemetry columns used by the anomaly-detection autoencoder (Layer 2)
TELEMETRY_COLUMNS: list[str] = [
    "SessionTime",
    "Driver",
    "Speed",
    "RPM",
    "nGear",
    "Throttle",
    "Brake",
    "DRS",
    "Distance",
    "X",
    "Y",
    "Z",
]

LAP_METADATA_COLUMNS: list[str] = [
    "Driver",
    "LapNumber",
    "LapTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "Compound",
    "TyreLife",
    "FreshTyre",
    "TrackStatus",
    "IsAccurate",
]


def _configure_fastf1(cache_dir: Path) -> None:
    """Enable FastF1 disk cache to avoid redundant API calls."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    logger.info("fastf1_cache_enabled", cache_dir=str(cache_dir))


@timed("load_session")
def load_session(year: int, event: str | int, session: str) -> fastf1.core.Session:
    """Load and initialise a FastF1 session object.

    Args:
        year: Championship year (e.g. 2024).
        event: Grand Prix name or round number.
        session: Session identifier — ``R``, ``Q``, ``FP1``, ``FP2``, ``FP3``, ``S``.

    Returns:
        Loaded FastF1 session with telemetry available.

    Raises:
        ValueError: If the session fails to load or contains no laps.
    """
    session_obj = fastf1.get_session(year, event, session)
    session_obj.load(telemetry=True, weather=False, messages=False)

    if session_obj.laps is None or session_obj.laps.empty:
        raise ValueError(
            f"No lap data for {year} / {event} / {session}. "
            "Check event name and session code."
        )

    logger.info(
        "session_loaded",
        year=year,
        race_event=str(event),
        session=session,
        total_laps=len(session_obj.laps),
        drivers=session_obj.laps["Driver"].nunique(),
    )
    return session_obj


@timed("extract_telemetry")
def extract_telemetry(
    session_obj: fastf1.core.Session,
    driver: str | None = None,
) -> pd.DataFrame:
    """Extract per-sample telemetry for all laps (or a single driver).

    Args:
        session_obj: Loaded FastF1 session.
        driver: Optional three-letter driver code (e.g. ``VER``).

    Returns:
        DataFrame with telemetry samples and session metadata columns.

    Raises:
        ValueError: If no telemetry samples are found.
    """
    laps = session_obj.laps
    if driver:
        laps = laps.pick_driver(driver)
        if laps.empty:
            raise ValueError(f"Driver '{driver}' not found in session.")

    telemetry_frames: list[pd.DataFrame] = []

    for _, lap in laps.iterlaps():
        try:
            tel = lap.get_telemetry()
        except Exception as exc:
            logger.warning(
                "telemetry_skip",
                driver=lap["Driver"],
                lap_number=int(lap["LapNumber"]),
                error=str(exc),
            )
            continue

        if tel.empty:
            continue

        tel = tel.copy()
        tel["Driver"] = lap["Driver"]
        tel["LapNumber"] = lap["LapNumber"]
        tel["Compound"] = lap.get("Compound", pd.NA)
        tel["TyreLife"] = lap.get("TyreLife", pd.NA)

        available = [c for c in TELEMETRY_COLUMNS if c in tel.columns]
        meta_cols = ["LapNumber", "Compound", "TyreLife"]
        telemetry_frames.append(tel[available + meta_cols])

    if not telemetry_frames:
        raise ValueError("No telemetry samples extracted.")

    combined = pd.concat(telemetry_frames, ignore_index=True)
    combined["Session"] = str(session_obj.name)
    combined["Event"] = session_obj.event["EventName"]
    combined["Year"] = session_obj.event["EventDate"].year

    logger.info(
        "telemetry_extracted",
        rows=len(combined),
        drivers=combined["Driver"].nunique(),
        columns=list(combined.columns),
    )
    return combined


@timed("extract_lap_metadata")
def extract_lap_metadata(
    session_obj: fastf1.core.Session,
    driver: str | None = None,
) -> pd.DataFrame:
    """Extract lap-level metadata (sector times, compounds, accuracy flags).

    Args:
        session_obj: Loaded FastF1 session.
        driver: Optional three-letter driver code filter.

    Returns:
        DataFrame with one row per lap.
    """
    laps = session_obj.laps
    if driver:
        laps = laps.pick_driver(driver)

    available = [c for c in LAP_METADATA_COLUMNS if c in laps.columns]
    metadata = laps[available].copy()
    metadata["Session"] = str(session_obj.name)
    metadata["Event"] = session_obj.event["EventName"]
    metadata["Year"] = session_obj.event["EventDate"].year

    logger.info("lap_metadata_extracted", rows=len(metadata))
    return metadata


def _build_output_path(
    output_dir: Path,
    year: int,
    event: str,
    session: str,
    driver: str | None,
    suffix: str,
) -> Path:
    """Construct a deterministic parquet filename."""
    event_slug = event.replace(" ", "_").lower()
    driver_part = f"_{driver.lower()}" if driver else ""
    filename = f"{year}_{event_slug}_{session.lower()}{driver_part}_{suffix}.parquet"
    return output_dir / filename


@timed("save_parquet")
def save_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Persist a DataFrame as parquet and return the written path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("parquet_saved", path=str(path), rows=len(df))
    return path


def run_extraction(
    year: int,
    event: str | int,
    session: str,
    driver: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """End-to-end extraction: load session, extract, and persist parquet files.

    Args:
        year: Championship year.
        event: Grand Prix name or round number.
        session: Session code.
        driver: Optional driver filter.
        output_dir: Override output directory (defaults to ``data/raw``).

    Returns:
        Dict mapping artifact type (``telemetry``, ``laps``) to file path.
    """
    settings = get_settings()
    _configure_fastf1(settings.fastf1_cache_dir)

    session_obj = load_session(year, event, session)
    event_name = str(session_obj.event["EventName"])

    telemetry_df = extract_telemetry(session_obj, driver=driver)
    laps_df = extract_lap_metadata(session_obj, driver=driver)

    dest = output_dir or settings.raw_data_dir

    telemetry_path = _build_output_path(
        dest, year, event_name, session, driver, "telemetry"
    )
    laps_path = _build_output_path(
        dest, year, event_name, session, driver, "laps"
    )

    save_parquet(telemetry_df, telemetry_path)
    save_parquet(laps_df, laps_path)

    return {"telemetry": telemetry_path, "laps": laps_path}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Extract F1 telemetry data via FastF1 and save as parquet.",
    )
    parser.add_argument("--year", type=int, required=True, help="Championship year")
    parser.add_argument(
        "--event",
        required=True,
        help='Grand Prix name (e.g. "Monaco") or round number (e.g. 6)',
    )
    parser.add_argument(
        "--session",
        required=True,
        choices=["R", "Q", "FP1", "FP2", "FP3", "S"],
        help="Session identifier",
    )
    parser.add_argument(
        "--driver",
        default=None,
        help="Three-letter driver code filter (e.g. VER)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: data/raw)",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(debug=args.debug)

    # Coerce numeric event strings to int for round-number lookups
    event: str | int = args.event
    if isinstance(event, str) and event.isdigit():
        event = int(event)

    try:
        artifacts = run_extraction(
            year=args.year,
            event=event,
            session=args.session,
            driver=args.driver,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        logger.error("extraction_failed", error=str(exc))
        return 1

    for artifact_type, path in artifacts.items():
        print(f"  {artifact_type}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
