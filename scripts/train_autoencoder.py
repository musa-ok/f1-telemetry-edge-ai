"""PyTorch autoencoder training pipeline for F1 telemetry anomaly detection.

Reads all ``*_telemetry.parquet`` files from ``data/raw/``, fits a
``MinMaxScaler``, trains an autoencoder on Apple Silicon MPS (when
available), and exports artifacts to ``models/``:

- ``scaler.pkl``       — fitted sklearn MinMaxScaler
- ``autoencoder.onnx`` — ONNX inference graph
- ``training_metadata.json`` — feature schema, threshold, hyper-params

Usage
-----
    python -m scripts.train_autoencoder
    python -m scripts.train_autoencoder --epochs 50 --batch-size 512
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from data.features import TELEMETRY_FEATURE_COLUMNS
from observability import get_logger, setup_logging, timed

logger = get_logger(__name__)

DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_THRESHOLD_PERCENTILE = 95.0
TELEMETRY_FILE_SUFFIX = "_telemetry.parquet"


@dataclass(frozen=True)
class TrainingArtifacts:
    """Paths to persisted training outputs."""

    scaler_path: Path
    onnx_path: Path
    metadata_path: Path


@dataclass(frozen=True)
class TrainingMetadata:
    """Serializable metadata consumed by the inference layer."""

    feature_columns: list[str]
    input_dim: int
    anomaly_threshold: float
    threshold_percentile: float
    epochs: int
    batch_size: int
    learning_rate: float
    train_samples: int
    val_samples: int
    mean_val_reconstruction_error: float
    hidden_dims: list[int]
    latent_dim: int


class TelemetryAutoencoder(nn.Module):
    """Symmetric feed-forward autoencoder for telemetry reconstruction.

    Architecture: input → encoder → latent → decoder → reconstruction.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (32, 16),
        latent_dim: int = 8,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        encoder_layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden in hidden_dims:
            encoder_layers.extend([nn.Linear(prev_dim, hidden), nn.ReLU()])
            prev_dim = hidden
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        prev_dim = latent_dim
        for hidden in reversed(hidden_dims):
            decoder_layers.extend([nn.Linear(prev_dim, hidden), nn.ReLU()])
            prev_dim = hidden
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input and reconstruct it."""
        latent = self.encoder(x)
        return self.decoder(latent)


def resolve_device(prefer_mps: bool = True) -> torch.device:
    """Select the best available compute device, preferring Apple MPS.

    Args:
        prefer_mps: When True, use ``mps`` if the backend is available.

    Returns:
        A ``torch.device`` for model placement and training.
    """
    if prefer_mps and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    logger.info("device_selected", device=str(device))
    return device


@timed("load_telemetry_parquets")
def load_telemetry_parquets(raw_dir: Path) -> pd.DataFrame:
    """Load and concatenate all telemetry parquet files under ``raw_dir``.

    Only files ending with ``_telemetry.parquet`` are loaded. Companion
    ``*_laps.parquet`` files (lap metadata) are intentionally skipped.

    Args:
        raw_dir: Directory containing telemetry parquet files.

    Returns:
        Combined telemetry DataFrame.

    Raises:
        FileNotFoundError: If no telemetry parquet files are found.
    """
    all_parquet_files = sorted(raw_dir.glob("*.parquet"))
    telemetry_files = [
        path for path in all_parquet_files if path.name.endswith(TELEMETRY_FILE_SUFFIX)
    ]
    skipped_files = [
        path for path in all_parquet_files if path not in telemetry_files
    ]

    if skipped_files:
        logger.info(
            "parquet_files_skipped",
            count=len(skipped_files),
            files=[path.name for path in skipped_files],
            reason="not_telemetry",
        )

    if not telemetry_files:
        raise FileNotFoundError(
            f"No telemetry parquet files matching '*{TELEMETRY_FILE_SUFFIX}' "
            f"found in {raw_dir}. Found: {[p.name for p in all_parquet_files]}"
        )

    frames: list[pd.DataFrame] = []
    for path in telemetry_files:
        df = pd.read_parquet(path)
        frames.append(df)
        logger.info(
            "parquet_loaded",
            file=path.name,
            rows=len(df),
            columns=list(df.columns),
        )

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "telemetry_concatenated",
        files=len(telemetry_files),
        total_rows=len(combined),
    )
    return combined


@timed("preprocess_features")
def preprocess_features(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[np.ndarray, MinMaxScaler]:
    """Select numerical features, coerce dtypes, handle NaNs, and scale to [0, 1].

    Non-feature columns (Driver, SessionTime, Compound, etc.) are dropped.
    Boolean columns such as ``Brake`` are cast to float before scaling.

    Args:
        df: Raw telemetry DataFrame.
        feature_columns: Column names to use as model inputs.

    Returns:
        Scaled feature matrix and the fitted ``MinMaxScaler``.

    Raises:
        ValueError: If required columns are absent or no valid rows remain.
    """
    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    dropped_columns = [c for c in df.columns if c not in feature_columns]
    logger.info(
        "non_feature_columns_dropped",
        count=len(dropped_columns),
        columns=dropped_columns,
    )

    features = df[feature_columns].copy()

    for col in feature_columns:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    features = features.replace([np.inf, -np.inf], np.nan)

    initial_rows = len(features)
    null_counts = features.isnull().sum()
    if null_counts.any():
        logger.warning(
            "missing_values_detected",
            null_counts=null_counts[null_counts > 0].to_dict(),
        )
        features = features.fillna(features.median(numeric_only=True))

    features = features.dropna()
    dropped_rows = initial_rows - len(features)
    if dropped_rows:
        logger.warning("rows_dropped_after_cleaning", count=dropped_rows)

    features = features.astype(np.float32)
    if features.empty:
        raise ValueError("No telemetry rows available after preprocessing.")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features.values)

    logger.info(
        "features_preprocessed",
        samples=len(scaled),
        feature_dim=scaled.shape[1],
        dtypes={col: str(features[col].dtype) for col in feature_columns},
    )
    return scaled, scaler


@timed("train_autoencoder")
def train_autoencoder(
    model: TelemetryAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> list[float]:
    """Train the autoencoder with MSE reconstruction loss.

    Args:
        model: Untrained autoencoder module.
        train_loader: Training mini-batch loader.
        val_loader: Validation mini-batch loader.
        device: Target device (``mps``, ``cuda``, or ``cpu``).
        epochs: Number of full passes over the training set.
        learning_rate: Adam learning rate.

    Returns:
        Per-epoch validation MSE losses.
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)

    val_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = 0

        for batch_x, in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            reconstruction = model(batch_x)
            loss = criterion(reconstruction, batch_x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_batches += 1

        model.eval()
        epoch_val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_x, in val_loader:
                batch_x = batch_x.to(device)
                reconstruction = model(batch_x)
                loss = criterion(reconstruction, batch_x)
                epoch_val_loss += loss.item()
                val_batches += 1

        avg_train = train_loss / max(train_batches, 1)
        avg_val = epoch_val_loss / max(val_batches, 1)
        val_losses.append(avg_val)

        logger.info(
            "training_epoch",
            epoch=epoch,
            epochs=epochs,
            train_loss=round(avg_train, 6),
            val_loss=round(avg_val, 6),
            device=str(device),
        )

    return val_losses


@timed("compute_reconstruction_errors")
def compute_reconstruction_errors(
    model: TelemetryAutoencoder,
    data: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error on scaled features.

    Args:
        model: Trained autoencoder in eval mode.
        data: Scaled feature matrix of shape ``(n_samples, n_features)``.
        device: Device used for forward passes.
        batch_size: Mini-batch size for inference.

    Returns:
        1-D array of per-sample reconstruction errors.
    """
    model.eval()
    errors: list[np.ndarray] = []
    tensor = torch.from_numpy(data.astype(np.float32))

    with torch.no_grad():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            reconstruction = model(batch)
            batch_errors = torch.mean((batch - reconstruction) ** 2, dim=1)
            errors.append(batch_errors.cpu().numpy())

    return np.concatenate(errors)


@timed("export_onnx")
def export_onnx(model: TelemetryAutoencoder, onnx_path: Path, input_dim: int) -> None:
    """Export the trained model to ONNX format (CPU graph).

    Args:
        model: Trained autoencoder module.
        onnx_path: Destination ``.onnx`` file path.
        input_dim: Number of input features.
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    logger.info("onnx_exported", path=str(onnx_path), input_dim=input_dim)


@timed("save_artifacts")
def save_artifacts(
    scaler: MinMaxScaler,
    metadata: TrainingMetadata,
    models_dir: Path,
) -> TrainingArtifacts:
    """Persist scaler, metadata, and return artifact paths."""
    models_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = models_dir / "scaler.pkl"
    onnx_path = models_dir / "autoencoder.onnx"
    metadata_path = models_dir / "training_metadata.json"

    joblib.dump(scaler, scaler_path)
    metadata_json = json.dumps(asdict(metadata), indent=2)
    metadata_path.write_text(metadata_json, encoding="utf-8")

    # Docker-friendly aliases consumed by the inference loader.
    (models_dir / "model_metadata.json").write_text(metadata_json, encoding="utf-8")
    (models_dir / "model_info.json").write_text(metadata_json, encoding="utf-8")

    logger.info(
        "artifacts_saved",
        scaler_path=str(scaler_path),
        metadata_path=str(metadata_path),
    )
    return TrainingArtifacts(
        scaler_path=scaler_path,
        onnx_path=onnx_path,
        metadata_path=metadata_path,
    )


def run_training(
    raw_data_dir: Path,
    models_dir: Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    val_split: float = DEFAULT_VAL_SPLIT,
    threshold_percentile: float = DEFAULT_THRESHOLD_PERCENTILE,
    hidden_dims: tuple[int, ...] = (32, 16),
    latent_dim: int = 8,
) -> TrainingArtifacts:
    """End-to-end training pipeline.

    Args:
        raw_data_dir: Directory with telemetry parquet files.
        models_dir: Output directory for model artifacts.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        learning_rate: Adam learning rate.
        val_split: Fraction of data held out for validation.
        threshold_percentile: Percentile of val errors used as anomaly threshold.
        hidden_dims: Encoder/decoder hidden layer sizes.
        latent_dim: Bottleneck dimension.

    Returns:
        Paths to all persisted artifacts (ONNX path included after export).
    """
    device = resolve_device(prefer_mps=True)
    feature_columns = TELEMETRY_FEATURE_COLUMNS

    df = load_telemetry_parquets(raw_data_dir)
    scaled, scaler = preprocess_features(df, feature_columns)
    input_dim = scaled.shape[1]

    x_train, x_val = train_test_split(
        scaled,
        test_size=val_split,
        random_state=42,
        shuffle=True,
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    model = TelemetryAutoencoder(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        latent_dim=latent_dim,
    )

    train_autoencoder(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    val_errors = compute_reconstruction_errors(model, x_val, device=device)
    anomaly_threshold = float(np.percentile(val_errors, threshold_percentile))
    mean_val_error = float(np.mean(val_errors))

    logger.info(
        "anomaly_threshold_computed",
        threshold=round(anomaly_threshold, 8),
        threshold_percentile=threshold_percentile,
        mean_val_error=round(mean_val_error, 8),
    )

    metadata = TrainingMetadata(
        feature_columns=feature_columns,
        input_dim=input_dim,
        anomaly_threshold=anomaly_threshold,
        threshold_percentile=threshold_percentile,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        train_samples=len(x_train),
        val_samples=len(x_val),
        mean_val_reconstruction_error=mean_val_error,
        hidden_dims=list(hidden_dims),
        latent_dim=latent_dim,
    )

    artifacts = save_artifacts(scaler, metadata, models_dir)
    export_onnx(model, artifacts.onnx_path, input_dim=input_dim)

    return artifacts


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Train a telemetry autoencoder and export ONNX artifacts.",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=settings.raw_data_dir,
        help="Directory containing *_telemetry.parquet files",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=settings.models_dir,
        help="Output directory for scaler, ONNX, and metadata",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--val-split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=DEFAULT_THRESHOLD_PERCENTILE,
        help="Validation-error percentile used as the baseline anomaly threshold",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    setup_logging(debug=args.debug)

    try:
        artifacts = run_training(
            raw_data_dir=args.raw_data_dir,
            models_dir=args.models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            val_split=args.val_split,
            threshold_percentile=args.threshold_percentile,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("training_failed", error=str(exc))
        return 1
    except Exception as exc:
        logger.error("training_failed_unexpected", error=str(exc))
        raise

    print("Training complete. Artifacts:")
    print(f"  scaler:   {artifacts.scaler_path}")
    print(f"  onnx:     {artifacts.onnx_path}")
    print(f"  metadata: {artifacts.metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
