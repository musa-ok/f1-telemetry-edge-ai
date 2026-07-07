"""ONNX-based telemetry anomaly detector (Layer 2 — ML Inference).

Loads a trained autoencoder and MinMaxScaler, computes reconstruction
error (MSE) for incoming telemetry samples, and flags anomalies when
error exceeds a dynamically adjusted threshold sourced from training
metadata (``training_metadata.json`` / ``model_metadata.json``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.preprocessing import MinMaxScaler

from components.model_metadata import ModelMetadata, load_model_metadata
from config.settings import get_settings
from observability import get_logger, timed

logger = get_logger(__name__)


@dataclass(frozen=True)
class AnomalyResult:
    """Outcome of a single anomaly-detection call."""

    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    features: dict[str, float]


class AnomalyDetector:
    """Lightweight ONNX Runtime inference wrapper for telemetry anomalies.

    The detector loads artifacts strictly from ``models/``:
    - ``autoencoder.onnx`` — ONNX inference graph
    - ``scaler.pkl`` — fitted ``MinMaxScaler`` from training
    - metadata JSON — dynamic baseline threshold and feature schema

    Dynamic thresholding never uses hardcoded cutoffs. The baseline is
    read from metadata; rolling adaptation uses the training percentile.

    Args:
        model_path: Path to ``autoencoder.onnx``.
        scaler_path: Path to fitted ``scaler.pkl``.
        metadata_path: Optional explicit metadata JSON path.
        models_dir: Directory containing all artifacts (default from settings).
        rolling_window: Number of recent errors used for dynamic thresholding.
        dynamic_margin: Multiplier applied to the rolling percentile threshold.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        scaler_path: Path | None = None,
        metadata_path: Path | None = None,
        models_dir: Path | None = None,
        rolling_window: int | None = None,
        dynamic_margin: float | None = None,
    ) -> None:
        settings = get_settings()
        self._models_dir = models_dir or settings.models_dir
        self._model_path = model_path or (self._models_dir / "autoencoder.onnx")
        self._scaler_path = scaler_path or (self._models_dir / "scaler.pkl")
        self._metadata_path = metadata_path
        self._rolling_window = rolling_window or settings.anomaly_rolling_window
        self._dynamic_margin = dynamic_margin or settings.anomaly_dynamic_margin

        self._metadata = self._load_metadata()
        self._feature_columns = list(self._metadata.feature_columns)
        self._baseline_threshold = self._metadata.anomaly_threshold
        self._dynamic_percentile = self._metadata.threshold_percentile
        self._error_history: deque[float] = deque(maxlen=self._rolling_window)

        self._scaler = self._load_scaler()
        self._session = self._load_onnx_session()
        self._validate_scaler_sync()

        logger.info(
            "anomaly_detector_initialized",
            model_path=str(self._model_path),
            scaler_path=str(self._scaler_path),
            metadata_path=str(self._metadata.source_path),
            baseline_threshold=self._baseline_threshold,
            dynamic_percentile=self._dynamic_percentile,
            feature_columns=self._feature_columns,
        )

    def _load_metadata(self) -> ModelMetadata:
        """Load training metadata — required for threshold and feature schema."""
        if self._metadata_path is not None:
            if not self._metadata_path.exists():
                raise FileNotFoundError(
                    f"Metadata not found: {self._metadata_path}"
                )
            import json

            payload = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            return ModelMetadata.from_dict(payload, self._metadata_path)

        return load_model_metadata(self._models_dir)

    @timed("load_scaler")
    def _load_scaler(self) -> MinMaxScaler:
        """Load the persisted MinMaxScaler from training."""
        if not self._scaler_path.exists():
            raise FileNotFoundError(
                f"Scaler not found: {self._scaler_path}. "
                "Re-run scripts/train_autoencoder.py to regenerate models/scaler.pkl"
            )
        scaler: MinMaxScaler = joblib.load(self._scaler_path)
        return scaler

    def _validate_scaler_sync(self) -> None:
        """Ensure scaler dimensions match metadata feature schema."""
        expected = self._metadata.input_dim
        actual = getattr(self._scaler, "n_features_in_", None)
        if actual is None:
            actual = len(self._scaler.scale_)

        if int(actual) != expected:
            raise ValueError(
                f"Scaler feature count ({actual}) does not match metadata "
                f"input_dim ({expected}). Retrain or redeploy synchronized artifacts."
            )

        if list(self._feature_columns) != list(self._metadata.feature_columns):
            raise ValueError("Feature column order mismatch between detector and metadata")

        logger.info(
            "scaler_synchronized",
            scaler_path=str(self._scaler_path),
            n_features=int(actual),
            feature_minima=self._scaler.data_min_.tolist(),
            feature_maxima=self._scaler.data_max_.tolist(),
        )

    def _load_onnx_session(self) -> ort.InferenceSession:
        """Create an optimized ONNX Runtime inference session."""
        if not self._model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self._model_path}")

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session = ort.InferenceSession(
            str(self._model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        onnx_input = session.get_inputs()[0]
        if onnx_input.shape[-1] not in (self._metadata.input_dim, None):
            logger.warning(
                "onnx_input_dim_mismatch",
                onnx_dim=onnx_input.shape[-1],
                metadata_dim=self._metadata.input_dim,
            )
        return session

    @property
    def metadata(self) -> ModelMetadata:
        """Loaded training metadata."""
        return self._metadata

    @property
    def baseline_threshold(self) -> float:
        """Training-time baseline anomaly threshold from metadata."""
        return self._baseline_threshold

    @property
    def feature_columns(self) -> list[str]:
        """Ordered feature names expected by the model."""
        return list(self._feature_columns)

    def _compute_dynamic_threshold(self) -> float:
        """Derive threshold from metadata baseline and recent error history."""
        if not self._error_history:
            return self._baseline_threshold

        rolling_threshold = float(
            np.percentile(list(self._error_history), self._dynamic_percentile)
        )
        adapted = rolling_threshold * self._dynamic_margin
        return max(self._baseline_threshold, adapted)

    def _vectorize_input(
        self,
        telemetry_data_point: dict[str, Any] | np.ndarray | list[float],
    ) -> np.ndarray:
        """Convert a telemetry point to a scaled (1, n_features) array."""
        if isinstance(telemetry_data_point, dict):
            missing = [
                c for c in self._feature_columns if c not in telemetry_data_point
            ]
            if missing:
                raise ValueError(f"Missing telemetry features: {missing}")
            raw = np.array(
                [float(telemetry_data_point[c]) for c in self._feature_columns],
                dtype=np.float32,
            ).reshape(1, -1)
        else:
            raw = np.asarray(telemetry_data_point, dtype=np.float32).reshape(1, -1)
            if raw.shape[1] != len(self._feature_columns):
                raise ValueError(
                    f"Expected {len(self._feature_columns)} features, "
                    f"got shape {raw.shape}"
                )

        scaled = self._scaler.transform(raw).astype(np.float32)
        return scaled

    @timed("onnx_inference")
    def _run_inference(self, scaled_input: np.ndarray) -> np.ndarray:
        """Run ONNX autoencoder forward pass."""
        input_name = self._session.get_inputs()[0].name
        output_name = self._session.get_outputs()[0].name
        outputs = self._session.run(
            [output_name],
            {input_name: scaled_input},
        )
        return outputs[0]

    def detect_anomaly(
        self,
        telemetry_data_point: dict[str, Any] | np.ndarray | list[float],
    ) -> AnomalyResult:
        """Detect whether a telemetry sample is anomalous."""
        scaled = self._vectorize_input(telemetry_data_point)
        reconstruction = self._run_inference(scaled)

        reconstruction_error = float(np.mean((scaled - reconstruction) ** 2))
        threshold = self._compute_dynamic_threshold()
        is_anomaly = reconstruction_error > threshold

        self._error_history.append(reconstruction_error)

        if isinstance(telemetry_data_point, dict):
            features = {
                k: float(telemetry_data_point[k]) for k in self._feature_columns
            }
        else:
            arr = np.asarray(telemetry_data_point, dtype=np.float32).flatten()
            features = {
                col: float(val) for col, val in zip(self._feature_columns, arr)
            }

        logger.info(
            "anomaly_detection",
            is_anomaly=is_anomaly,
            reconstruction_error=round(reconstruction_error, 8),
            threshold=round(threshold, 8),
            baseline_threshold=round(self._baseline_threshold, 8),
        )

        return AnomalyResult(
            is_anomaly=is_anomaly,
            reconstruction_error=reconstruction_error,
            threshold=threshold,
            features=features,
        )

    def detect_batch(
        self,
        telemetry_batch: np.ndarray,
    ) -> list[AnomalyResult]:
        """Run anomaly detection on a batch of raw feature rows."""
        return [self.detect_anomaly(row) for row in telemetry_batch]
