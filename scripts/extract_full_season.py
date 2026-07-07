"""Bulk extraction of an entire F1 season's qualifying telemetry.

Fetches the official event schedule via FastF1, skips future or cancelled
rounds, and extracts Qualifying (``Q``) telemetry for all drivers per
event. Each round is isolated in a try-except so one failure does not
abort the full season pull.

Usage
-----
    python -m scripts.extract_full_season
    python -m scripts.extract_full_season --year 2024 --session Q
    python -m scripts.extract_full_season --skip-existing
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import fastf1
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from observability import get_logger, setup_logging, timed
from scripts.extract_telemetry import (
    _build_output_path,
    _configure_fastf1,
    extract_lap_metadata,
    extract_telemetry,
    load_session,
    save_parquet,
)

logger = get_logger(__name__)

DEFAULT_YEAR = 2024
DEFAULT_SESSION = "Q"


@dataclass
class SeasonExtractionSummary:
    """Aggregated results for a full-season extraction run."""

    year: int
    session: str
    total_events: int = 0
    skipped: int = 0
    succeeded: int = 0
    failed: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    failures: list[dict[str, str]] = field(default_factory=list)
    artifacts: list[Path] = field(default_factory=list)


def _event_datetime_utc(event_date: object) -> datetime | None:
    """Normalize a schedule EventDate to timezone-aware UTC."""
    if event_date is None or (isinstance(event_date, float) and pd.isna(event_date)):
        return None

    timestamp = pd.Timestamp(event_date)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.to_pydatetime()


def should_skip_event(
    event_row: pd.Series,
    *,
    now_utc: datetime | None = None,
) -> tuple[bool, str]:
    """Determine whether a schedule row should be skipped.

    Args:
        event_row: Single row from ``fastf1.get_event_schedule()``.
        now_utc: Reference time for future-event detection.

    Returns:
        ``(skip, reason)`` where reason is empty when the event is valid.
    """
    now = now_utc or datetime.now(UTC)
    round_number = int(event_row.get("RoundNumber", -1))
    event_name = str(event_row.get("EventName", ""))
    official_name = str(event_row.get("OfficialEventName", ""))

    if round_number <= 0:
        return True, "non_championship_round"

    for name in (event_name, official_name):
        lowered = name.lower()
        if "pre-season" in lowered or "pre season" in lowered:
            return True, "pre_season_testing"
        if "cancelled" in lowered or "canceled" in lowered:
            return True, "cancelled"

    event_dt = _event_datetime_utc(event_row.get("EventDate"))
    if event_dt is None:
        return True, "missing_event_date"

    if event_dt > now:
        return True, "future_event"

    return False, ""


@timed("extract_event")
def extract_event(
    year: int,
    round_number: int,
    event_name: str,
    session: str,
    output_dir: Path,
    *,
    skip_existing: bool = False,
) -> dict[str, Path]:
    """Extract and persist telemetry + lap metadata for a single event.

    Args:
        year: Championship year.
        round_number: Event round number from the official schedule.
        event_name: Human-readable event name (for logging).
        session: Session code (default ``Q``).
        output_dir: Destination directory for parquet files.
        skip_existing: When True, skip if telemetry parquet already exists.

    Returns:
        Dict mapping artifact type to written file path.

    Raises:
        Exception: Propagates load/extract/save failures to the caller.
    """
    session_obj = load_session(year, round_number, session)
    resolved_name = str(session_obj.event["EventName"])

    telemetry_path = _build_output_path(
        output_dir, year, resolved_name, session, None, "telemetry"
    )
    laps_path = _build_output_path(
        output_dir, year, resolved_name, session, None, "laps"
    )

    if skip_existing and telemetry_path.exists() and laps_path.exists():
        logger.info(
            "event_skipped_existing",
            round_number=round_number,
            race_event=resolved_name,
            telemetry_path=str(telemetry_path),
        )
        return {"telemetry": telemetry_path, "laps": laps_path}

    telemetry_df = extract_telemetry(session_obj, driver=None)
    laps_df = extract_lap_metadata(session_obj, driver=None)

    save_parquet(telemetry_df, telemetry_path)
    save_parquet(laps_df, laps_path)

    logger.info(
        "event_extraction_complete",
        round_number=round_number,
        race_event=resolved_name,
        session=session,
        telemetry_rows=len(telemetry_df),
        lap_rows=len(laps_df),
    )
    return {"telemetry": telemetry_path, "laps": laps_path}


@timed("extract_full_season")
def extract_full_season(
    year: int = DEFAULT_YEAR,
    session: str = DEFAULT_SESSION,
    output_dir: Path | None = None,
    *,
    skip_existing: bool = False,
) -> SeasonExtractionSummary:
    """Extract qualifying telemetry for every valid event in a season.

    Args:
        year: Championship year (e.g. 2024).
        session: Session identifier (default ``Q``).
        output_dir: Output directory (defaults to ``data/raw``).
        skip_existing: Skip events whose parquet files already exist.

    Returns:
        Summary statistics for the season run.
    """
    settings = get_settings()
    dest = output_dir or settings.raw_data_dir
    dest.mkdir(parents=True, exist_ok=True)

    _configure_fastf1(settings.fastf1_cache_dir)

    schedule = fastf1.get_event_schedule(year)
    summary = SeasonExtractionSummary(
        year=year,
        session=session,
        total_events=len(schedule),
    )

    logger.info(
        "season_schedule_loaded",
        year=year,
        total_events=summary.total_events,
        session=session,
        output_dir=str(dest),
    )

    now_utc = datetime.now(UTC)

    for _, event_row in schedule.iterrows():
        round_number = int(event_row["RoundNumber"])
        event_name = str(event_row.get("EventName", f"Round {round_number}"))

        skip, reason = should_skip_event(event_row, now_utc=now_utc)
        if skip:
            summary.skipped += 1
            summary.skip_reasons[reason] = summary.skip_reasons.get(reason, 0) + 1
            logger.info(
                "event_skipped",
                round_number=round_number,
                race_event=event_name,
                reason=reason,
            )
            continue

        try:
            artifacts = extract_event(
                year=year,
                round_number=round_number,
                event_name=event_name,
                session=session,
                output_dir=dest,
                skip_existing=skip_existing,
            )
            summary.succeeded += 1
            summary.artifacts.append(artifacts["telemetry"])
            summary.artifacts.append(artifacts["laps"])
        except Exception as exc:
            summary.failed += 1
            failure = {
                "round_number": str(round_number),
                "race_event": event_name,
                "error": str(exc),
            }
            summary.failures.append(failure)
            logger.error(
                "event_extraction_failed",
                round_number=round_number,
                race_event=event_name,
                session=session,
                error=str(exc),
            )
            continue

    logger.info(
        "season_extraction_complete",
        year=year,
        session=session,
        total_events=summary.total_events,
        succeeded=summary.succeeded,
        skipped=summary.skipped,
        failed=summary.failed,
        skip_reasons=summary.skip_reasons,
    )
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Extract full-season F1 qualifying telemetry to parquet.",
    )
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument(
        "--session",
        type=str,
        default=DEFAULT_SESSION,
        choices=["R", "Q", "FP1", "FP2", "FP3", "S"],
        help="Session to extract (default: Q)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.raw_data_dir,
        help="Output directory (default: data/raw)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip events whose parquet files already exist",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(debug=args.debug)

    summary = extract_full_season(
        year=args.year,
        session=args.session,
        output_dir=args.output_dir,
        skip_existing=args.skip_existing,
    )

    print(f"\nSeason {summary.year} extraction complete ({summary.session})")
    print(f"  Total schedule rows : {summary.total_events}")
    print(f"  Succeeded           : {summary.succeeded}")
    print(f"  Skipped             : {summary.skipped} {summary.skip_reasons or ''}")
    print(f"  Failed              : {summary.failed}")

    if summary.failures:
        print("\nFailures:")
        for failure in summary.failures:
            print(
                f"  Round {failure['round_number']} "
                f"({failure['race_event']}): {failure['error']}"
            )

    if summary.artifacts:
        print(f"\nWrote {len(summary.artifacts)} parquet files to {args.output_dir}")

    return 1 if summary.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
