"""Training artifact metadata loader for inference synchronization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from observability import get_logger, timed

logger = get_logger(__name__)

METADATA_FILENAMES: tuple[str, ...] = (
    "training_metadata.json",
    "model_metadata.json",
    "model_info.json",
)


@dataclass(frozen=True)
class ModelMetadata:
    """Deserialized training metadata consumed at inference time."""

    feature_columns: list[str]
    input_dim: int
    anomaly_threshold: float
    threshold_percentile: float
    mean_val_reconstruction_error: float
    source_path: Path

    @classmethod
    def from_dict(cls, payload: dict, source_path: Path) -> ModelMetadata:
        """Parse metadata JSON into a typed object."""
        feature_columns = list(payload["feature_columns"])
        input_dim = int(payload["input_dim"])
        if input_dim != len(feature_columns):
            raise ValueError(
                f"Metadata input_dim ({input_dim}) does not match "
                f"feature_columns length ({len(feature_columns)})"
            )

        return cls(
            feature_columns=feature_columns,
            input_dim=input_dim,
            anomaly_threshold=float(payload["anomaly_threshold"]),
            threshold_percentile=float(payload.get("threshold_percentile", 95.0)),
            mean_val_reconstruction_error=float(
                payload.get("mean_val_reconstruction_error", 0.0)
            ),
            source_path=source_path,
        )


def resolve_metadata_path(models_dir: Path) -> Path:
    """Locate the first available metadata file under ``models_dir``.

    Args:
        models_dir: Directory containing trained artifacts.

    Returns:
        Path to the resolved metadata JSON file.

    Raises:
        FileNotFoundError: If no known metadata file exists.
    """
    for filename in METADATA_FILENAMES:
        candidate = models_dir / filename
        if candidate.exists():
            return candidate

    searched = ", ".join(METADATA_FILENAMES)
    raise FileNotFoundError(
        f"No model metadata file found in {models_dir}. "
        f"Expected one of: {searched}"
    )


@timed("load_model_metadata")
def load_model_metadata(models_dir: Path) -> ModelMetadata:
    """Load and validate model metadata for inference.

    Args:
        models_dir: Directory containing ONNX model, scaler, and metadata.

    Returns:
        Parsed ``ModelMetadata`` instance.

    Raises:
        FileNotFoundError: If metadata is missing.
        ValueError: If metadata is invalid or incomplete.
    """
    metadata_path = resolve_metadata_path(models_dir)
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    if "anomaly_threshold" not in payload:
        raise ValueError(
            f"Metadata file {metadata_path.name} is missing 'anomaly_threshold'"
        )

    metadata = ModelMetadata.from_dict(payload, metadata_path)
    logger.info(
        "model_metadata_loaded",
        path=str(metadata_path),
        anomaly_threshold=metadata.anomaly_threshold,
        threshold_percentile=metadata.threshold_percentile,
        input_dim=metadata.input_dim,
        feature_columns=metadata.feature_columns,
    )
    return metadata
