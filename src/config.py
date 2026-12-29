"""Configuration loader for the Drive-Safe Motor Insurance Chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    openai_api_key: str
    openai_model: str
    groq_api_key: str
    groq_model: str
    ollama_base_url: str
    ollama_model: str
    data_dir: Path
    knowledge_file: Path | None
    top_k_chunks: int
    max_history_turns: int


def get_settings() -> Settings:
    """Return validated application settings from environment variables."""
    raw_data_dir = os.getenv("DATA_DIR", "data")
    data_path = Path(raw_data_dir)
    if not data_path.is_absolute():
        data_path = BASE_DIR / data_path

    raw_knowledge_file = os.getenv("KNOWLEDGE_FILE", "knowledge.md").strip()
    knowledge_path: Path | None = None
    if raw_knowledge_file:
        kp = Path(raw_knowledge_file)
        knowledge_path = kp if kp.is_absolute() else BASE_DIR / kp

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1").strip(),
        data_dir=data_path,
        knowledge_file=knowledge_path,
        top_k_chunks=max(1, int(os.getenv("TOP_K_CHUNKS", "6"))),
        max_history_turns=max(1, int(os.getenv("MAX_HISTORY_TURNS", "8"))),
    )
