"""Configuration unique du mini-RAG.

Toutes les valeurs ont un défaut raisonnable et peuvent être surchargées
par variable d'environnement (préfixe MINI_RAG_), sans toucher au code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MINI_RAG_{name}", default)


@dataclass(frozen=True)
class Config:
    docs_dir: Path = field(default_factory=lambda: Path(_env("DOCS_DIR", str(PROJECT_ROOT / "docs"))))
    db_dir: Path = field(default_factory=lambda: Path(_env("DB_DIR", str(PROJECT_ROOT / "chroma_db"))))
    collection: str = field(default_factory=lambda: _env("COLLECTION", "machines"))

    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:3b"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "bge-m3"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0.1")))
    request_timeout: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT", "600")))
    # Contexte du LLM en tokens : une requête en utilise ~2 000 (consigne + top_k extraits).
    # Sans ce plafond, Ollama réserve le maximum du modèle (32 768 pour qwen2.5) en mémoire GPU.
    context_window: int = field(default_factory=lambda: int(_env("CONTEXT_WINDOW", "8192")))

    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "512")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "64")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "3")))

    # Recherche : "vector" (sémantique seule) ou "hybrid" (sémantique + BM25, fusion RRF)
    retrieval: str = field(default_factory=lambda: _env("RETRIEVAL", "hybrid"))
    # Reranker cross-encoder (modèle Hugging Face) ; vide = désactivé
    reranker: str = field(default_factory=lambda: _env("RERANKER", "BAAI/bge-reranker-v2-m3"))
    # Nombre de candidats passés à la fusion / au reranker avant de garder top_k
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "10")))


def get_config() -> Config:
    return Config()
