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
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.readers.file.base import default_file_metadata_func
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import Config, get_config
from .prompts import QA_TEMPLATE
from .retrieval import BM25Index, Reranker, reciprocal_rank_fusion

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


class _PipelineRetriever(BaseRetriever):
    """Adapte la chaîne de recherche du RAG à l'interface LlamaIndex (pour le query engine)."""

    def __init__(self, rag: RAG, top_k: int, domain: str | None):
        super().__init__()
        self._rag, self._top_k, self._domain = rag, top_k, domain

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self._rag.retrieve_nodes(query_bundle.query_str, self._top_k, self._domain)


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
            context_window=c.context_window,
        )
        Settings.embed_model = OllamaEmbedding(model_name=c.embed_model, base_url=c.ollama_url)
        Settings.node_parser = SentenceSplitter(chunk_size=c.chunk_size, chunk_overlap=c.chunk_overlap)

        self._db = chromadb.PersistentClient(path=str(c.db_dir))
        self._collection = self._db.get_or_create_collection(c.collection)
        self._index: VectorStoreIndex | None = None
        self._bm25: BM25Index | None = None
        self._reranker = Reranker(c.reranker) if c.reranker else None
        self._prompt = PromptTemplate(QA_TEMPLATE)

    # --- Index ---------------------------------------------------------------
    def chunk_count(self) -> int:
        return self._collection.count()

    def build_index(self, rebuild: bool = False, show_progress: bool = True) -> VectorStoreIndex:
        """Charge l'index depuis Chroma, ou le construit à partir des PDF s'il est vide."""
        self._bm25 = None  # reconstruit à la demande à partir du nouvel index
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
            self._index = VectorStoreIndex.from_documents(docs, storage_context=storage, show_progress=show_progress)
        else:
            self._index = VectorStoreIndex.from_vector_store(vector_store)
        return self._index

    @property
    def index(self) -> VectorStoreIndex:
        if self._index is None:
            self.build_index()
        return self._index

    def _bm25_index(self) -> BM25Index:
        """Index BM25 construit à partir des chunks stockés dans Chroma (même découpage)."""
        if self._bm25 is None:
            got = self._collection.get(include=["documents", "metadatas"])
            nodes = [metadata_dict_to_node(m, text=d) for d, m in zip(got["documents"], got["metadatas"], strict=True)]
            self._bm25 = BM25Index(nodes)
        return self._bm25

    # --- Requêtes ------------------------------------------------------------
    @staticmethod
    def _filters(domain: str | None) -> MetadataFilters | None:
        return MetadataFilters(filters=[MetadataFilter(key="domain", value=domain)]) if domain else None

    def retrieve_nodes(self, question: str, top_k: int | None = None, domain: str | None = None) -> list[NodeWithScore]:
        """Chaîne de recherche configurable :
        vecteurs (ou vecteurs + BM25 fusionnés) -> reranker optionnel -> top_k extraits.
        """
        c = self.config
        top_k = top_k or c.top_k
        # Sans reranker ni hybride, inutile de chercher plus large que top_k
        depth = max(c.candidates, top_k) if (c.retrieval == "hybrid" or self._reranker) else top_k

        vector = self.index.as_retriever(similarity_top_k=depth, filters=self._filters(domain)).retrieve(question)
        if c.retrieval == "hybrid":
            candidates = reciprocal_rank_fusion([vector, self._bm25_index().search(question, depth, domain)])[:depth]
        elif c.retrieval == "vector":
            candidates = vector
        else:
            raise ValueError(f"MINI_RAG_RETRIEVAL inconnu : {c.retrieval!r} (vector | hybrid)")

        if self._reranker:
            return self._reranker.rerank(question, candidates, top_k)
        return candidates[:top_k]

    def retrieve(self, question: str, top_k: int | None = None, domain: str | None = None) -> list[Source]:
        """Recherche seule (sans LLM) : utile pour évaluer le retrieval."""
        return _to_sources(self.retrieve_nodes(question, top_k, domain))

    def ask(self, question: str, top_k: int | None = None, domain: str | None = None) -> Answer:
        """Recherche + génération d'une réponse sourcée (domain : "agro", "pharma" ou None)."""
        retriever = _PipelineRetriever(self, top_k or self.config.top_k, domain)
        engine = RetrieverQueryEngine.from_args(retriever, text_qa_template=self._prompt)
        response = engine.query(question)
        return Answer(question=question, answer=str(response).strip(), sources=_to_sources(response.source_nodes))
