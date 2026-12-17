"""Cœur du mini-RAG : indexation des PDF, recherche et génération de réponses.

Utilisé à l'identique par l'interface Streamlit (app.py), l'API (api.py)
et le banc d'évaluation (eval/run_eval.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chromadb
from llama_index.core import (
    PromptTemplate,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import Config, get_config
from .prompts import QA_TEMPLATE


@dataclass
class Source:
    file_name: str
    page: str
    score: float | None
    text: str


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
            docs = SimpleDirectoryReader(str(self.config.docs_dir), required_exts=[".pdf"]).load_data()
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
    def retrieve(self, question: str, top_k: int | None = None) -> list[Source]:
        """Recherche seule (sans LLM) : utile pour évaluer le retrieval."""
        retriever = self.index.as_retriever(similarity_top_k=top_k or self.config.top_k)
        return _to_sources(retriever.retrieve(question))

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        """Recherche + génération d'une réponse sourcée."""
        engine = self.index.as_query_engine(
            similarity_top_k=top_k or self.config.top_k,
            text_qa_template=self._prompt,
        )
        response = engine.query(question)
        return Answer(question=question, answer=str(response).strip(), sources=_to_sources(response.source_nodes))
