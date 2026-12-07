"""Application configuration and environment variable management."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()


class Settings:
    """Centralized settings loaded from environment variables."""

    BASE_DIR: Path = BASE_DIR
    DEFAULT_DB_PATH: Path = BASE_DIR / "prompt_eval.db"

    @property
    def database_url(self) -> str:
        default_url = f"sqlite:///{self.DEFAULT_DB_PATH.as_posix()}"
        return os.getenv("DATABASE_URL", default_url)

    @property
    def groq_api_key(self) -> str | None:
        return os.getenv("GROQ_API_KEY")

    @property
    def gemini_api_key(self) -> str | None:
        return os.getenv("GEMINI_API_KEY")

    @property
    def default_llm_provider(self) -> str:
        return os.getenv("LLM_PROVIDER", "groq").strip().lower()

    @property
    def default_groq_model(self) -> str:
        return os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

    @property
    def default_gemini_model(self) -> str:
        return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    @property
    def default_judge_provider(self) -> str:
        return os.getenv("JUDGE_PROVIDER", "groq").strip().lower()

    @property
    def default_groq_judge_model(self) -> str:
        return os.getenv("GROQ_JUDGE_MODEL", "qwen/qwen3.8-27b").strip()

    @property
    def default_gemini_judge_model(self) -> str:
        return os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite").strip()

    @property
    def judge_fallback_model(self) -> str | None:
        val = os.getenv("JUDGE_FALLBACK_MODEL", "").strip()
        return val or None

    @property
    def judge_fallback_provider(self) -> str | None:
        val = os.getenv("JUDGE_FALLBACK_PROVIDER", "").strip().lower()
        return val or None

    @property
    def judge_max_concurrency(self) -> int:
        raw = os.getenv("JUDGE_MAX_CONCURRENCY", "2").strip()
        try:
            return max(1, int(raw))
        except ValueError:
            return 2

    @property
    def generator_max_tokens(self) -> int:
        raw = os.getenv("GENERATOR_MAX_TOKENS", "2048").strip()
        try:
            return max(1, int(raw))
        except ValueError:
            return 2048

    @property
    def backend_url(self) -> str:
        return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")

    @property
    def cors_allow_origins(self) -> list[str]:
        raw = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:8501")
        origins = [item.strip() for item in raw.split(",") if item.strip()]
        return origins or ["http://localhost:8501"]


settings = Settings()
