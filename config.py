"""Configuration loader for the Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    pdf_path: Path
    chroma_dir: Path
    collection_prefix: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    gemini_api_key: str | None
    gemini_model: str
    gemini_embedding_model: str
    local_embedding_model: str
    min_similarity_score: float

    @property
    def use_gemini(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def collection_name(self) -> str:
        """Scope collection name by embedding provider to avoid dimension mismatches."""
        suffix = "gemini" if self.use_gemini else "local"
        return f"{self.collection_prefix}_{suffix}"


def _resolve_path(raw: str, default: Path) -> Path:
    path = Path(raw) if raw else default
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def get_settings() -> Settings:
    """Build immutable settings from the current environment."""
    return Settings(
        pdf_path=_resolve_path(
            os.getenv("PDF_PATH", ""),
            BASE_DIR / "data" / "arthashastra_and_gita_compendium_50p.pdf",
        ),
        chroma_dir=_resolve_path(
            os.getenv("CHROMA_DIR", ""),
            BASE_DIR / "chroma_db",
        ),
        collection_prefix=os.getenv("CHROMA_COLLECTION", "statecraft_compendium"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "950")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "220")),
        top_k=int(os.getenv("TOP_K", "4")),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        local_embedding_model=os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        min_similarity_score=float(os.getenv("MIN_SIMILARITY_SCORE", "0.38")),
    )
