"""Application configuration loaded from environment variables / .env file."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    APP_NAME: str = "Body Forge AI — Exercise Assessment API"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    MODEL_DIR: str = "ml/saved_models"
    UPLOAD_DIR: str = "ml/data/uploads"
    POSE_MODEL_PATH: str = "ml/saved_models/pose_landmarker_full.task"
    MAX_UPLOAD_MB: int = 100
    DISABLE_VIDEO_TRANSFER: bool = False
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def model_dir_path(self) -> Path:
        p = Path(self.MODEL_DIR)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def upload_dir_path(self) -> Path:
        p = Path(self.UPLOAD_DIR)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def pose_model_file(self) -> Path:
        p = Path(self.POSE_MODEL_PATH)
        return p if p.is_absolute() else BACKEND_ROOT / p


settings = Settings()
