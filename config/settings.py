"""Centralized application settings via pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: two levels up from this file (config/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment-driven configuration for all system layers."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "F1 Telemetry & Predictive Maintenance"
    app_version: str = "0.1.0"
    debug: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    raw_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    models_dir: Path = Field(default=PROJECT_ROOT / "models")
    fastf1_cache_dir: Path = Field(default=PROJECT_ROOT / ".f1_cache")

    # Redis (pub/sub stream)
    redis_url: str = "redis://localhost:6379/0"
    redis_telemetry_channel: str = "f1:telemetry:stream"
    redis_anomaly_channel: str = "anomaly_alerts"

    # Cognitive layer
    f1_manual_path: Path = Field(default=PROJECT_ROOT / "data" / "mock_f1_manual.txt")
    recommendations_max_count: int = 10
    api_base_url: str = "http://localhost:8000"
    anomaly_rolling_window: int = 500
    anomaly_dynamic_margin: float = 1.05
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "phi3"

    def ensure_directories(self) -> None:
        """Create required filesystem directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.raw_data_dir,
            self.models_dir,
            self.fastf1_cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    settings = Settings()
    settings.ensure_directories()
    return settings
