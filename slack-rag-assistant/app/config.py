# app/config.py
import os
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Slack ──────────────────────────────────────────────────
    slack_bot_token: str = Field(default="")
    slack_signing_secret: str = Field(default="")
    slack_app_token: str = Field(default="")

    # ── Groq LLM ──────────────────────────────────────────────
    groq_api_key: str = Field(default="")

    # ── App ───────────────────────────────────────────────────
    app_env: str = Field(default="development")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # ── RAG ───────────────────────────────────────────────────
    vectorstore_path: str = Field(default="./vectorstore")
    documents_path: str = Field(default="./documents")
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=50)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    def model_post_init(self, __context) -> None:
        """Propagate secrets into os.environ so downstream libs can read them."""
        if self.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.groq_api_key


@lru_cache()
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
