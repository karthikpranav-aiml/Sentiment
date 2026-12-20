"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for MoodMirror backend."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    hf_emotion_model: str = "j-hartmann/emotion-english-distilroberta-base"
    database_path: str = str(ROOT_DIR / "backend" / "moodmirror.db")
    baseline_model_path: str = str(ROOT_DIR / "ml" / "saved_models" / "baseline_tfidf_lr.joblib")
    evaluation_metrics_path: str = str(ROOT_DIR / "ml" / "evaluation_metrics.json")
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    memory_window: int = 10

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
