"""Cœur du mini-RAG : indexation des PDF, recherche et génération de réponses.

Utilisé à l'identique par l'interface Streamlit (app.py), l'API (api.py)
et le banc d'évaluation (eval/run_eval.py).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from llama_index.core import (
    PromptTemplate,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers.file.base import default_file_metadata_func
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import Config, get_config
from .prompts import QA_TEMPLATE


# Métadonnées de docs/sources.csv ajoutées à chaque page indexée
SOURCE_FIELDS = ("title", "domain", "doc_type", "lang")
# Jamais dans le texte vectorisé ni dans le prompt : bruit, et le chemin local
# révèle le nom d'utilisateur de la machine.
HIDDEN_KEYS = ["file_path", "url", "licence"]


def load_sources(docs_dir: Path) -> dict[str, dict]:
    """Lit docs/sources.csv -> {nom_de_fichier: {title, domain, doc_type, lang}}."""
    path = Path(docs_dir) / "sources.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["file"]: {k: row[k] for k in SOURCE_FIELDS} for row in csv.DictReader(f)}


@dataclass
class Source:
    file_name: str
    page: str
    score: float | None
    text: str
    title: str = ""
    domain: str = ""


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)


def _to_sources(nodes) -> list[Source]:
    return [
        Source(
            file_name=n.metadata.get("file_name", "?"),
            page=str(n.metadata.get("page_label", "?")),
            score=n.score,
            text=n.get_content(),
            title=n.metadata.get("title", ""),
            domain=n.metadata.get("domain", ""),
        )
        for n in nodes
    ]


class RAG:
    """Point d'entrée unique : `RAG().ask("…")`."""

    def __init__(self, config: Config | None = None):
        self.config = config or get_config()
        c = self.config
        Settings.llm = Ollama(
            model=c.llm_model,
            base_url=c.ollama_url,
            request_timeout=c.request_timeout,
            temperature=c.temperature,
        )
        Settings.embed_model = OllamaEmbedding(model_name=c.embed_model, base_url=c.ollama_url)
        Settings.node_parser = SentenceSplitter(chunk_size=c.chunk_size, chunk_overlap=c.chunk_overlap)

        self._db = chromadb.PersistentClient(path=str(c.db_dir))
        self._collection = self._db.get_or_create_collection(c.collection)
        self._index: VectorStoreIndex | None = None
        self._prompt = PromptTemplate(QA_TEMPLATE)

    # --- Index ---------------------------------------------------------------
    def chunk_count(self) -> int:
        return self._collection.count()

    def build_index(self, rebuild: bool = False, show_progress: bool = True) -> VectorStoreIndex:
        """Charge l'index depuis Chroma, ou le construit à partir des PDF s'il est vide."""
        if rebuild:
            self._db.delete_collection(self.config.collection)
            self._collection = self._db.get_or_create_collection(self.config.collection)

        vector_store = ChromaVectorStore(chroma_collection=self._collection)
        if self._collection.count() == 0:
            # Un Document par page PDF, avec les métadonnées file_name et page_label
            sources = load_sources(self.config.docs_dir)

            def file_metadata(file_path: str, fs=None) -> dict:
                meta = default_file_metadata_func(file_path, fs)
                meta.update(sources.get(Path(file_path).name, {}))
                return meta

            docs = SimpleDirectoryReader(
                str(self.config.docs_dir), required_exts=[".pdf"], file_metadata=file_metadata
            ).load_data()
            for doc in docs:
                doc.excluded_embed_metadata_keys.extend(HIDDEN_KEYS)
                doc.excluded_llm_metadata_keys.extend(HIDDEN_KEYS)
            storage = StorageContext.from_defaults(vector_store=vector_store)
            self._index = VectorStoreIndex.from_documents(
                docs, storage_context=storage, show_progress=show_progress
            )
        else:
            self._index = VectorStoreIndex.from_vector_store(vector_store)
        return self._index

    @property
    def index(self) -> VectorStoreIndex:
        if self._index is None:
            self.build_index()
        return self._index

    # --- Requêtes ------------------------------------------------------------
    @staticmethod
    def _filters(domain: str | None) -> MetadataFilters | None:
        return MetadataFilters(filters=[MetadataFilter(key="domain", value=domain)]) if domain else None

    def retrieve(self, question: str, top_k: int | None = None, domain: str | None = None) -> list[Source]:
        """Recherche seule (sans LLM) : utile pour évaluer le retrieval."""
        retriever = self.index.as_retriever(
            similarity_top_k=top_k or self.config.top_k, filters=self._filters(domain)
        )
        return _to_sources(retriever.retrieve(question))

    def ask(self, question: str, top_k: int | None = None, domain: str | None = None) -> Answer:
        """Recherche + génération d'une réponse sourcée (domain : "agro", "pharma" ou None)."""
        engine = self.index.as_query_engine(
            similarity_top_k=top_k or self.config.top_k,
            text_qa_template=self._prompt,
            filters=self._filters(domain),
        )
        response = engine.query(question)
        return Answer(question=question, answer=str(response).strip(), sources=_to_sources(response.source_nodes))
