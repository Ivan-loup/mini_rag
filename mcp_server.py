"""
Serveur MCP du mini-RAG : la documentation agro & pharma comme outil pour un assistant IA.

Tout reste local : le serveur tourne sur la machine, parle à l'assistant par stdin/stdout,
et interroge l'index Chroma et Ollama comme l'interface et l'API.

Lancement (normalement par le client MCP, pas à la main) :  python mcp_server.py
Ajout à Claude Code :  claude mcp add mini-rag -- <chemin>/.venv/bin/python <chemin>/mcp_server.py
"""

from __future__ import annotations

import contextlib
import sys
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from mini_rag import RAG, Source, get_config
from mini_rag.evaluation import is_refusal
from mini_rag.rag import load_sources

Domain = Literal["agro", "pharma"]

server = MCPServer(
    name="mini-rag",
    log_level="WARNING",  # journaux sur stderr : seulement les problèmes
    title="Documentation agro & pharma (mini-RAG local)",
    instructions=(
        "Recherche dans 12 documents techniques et réglementaires (notices de machines "
        "agroalimentaires, codes d'hygiène, BPF, Annexe 1, ICH Q7, guide FDA). "
        "Utiliser search_docs pour obtenir des extraits sourcés et y répondre soi-même ; "
        "ask pour une réponse rédigée par le LLM local. Citer le document et la page."
    ),
)

# Lecture seule, sans effet hors de la machine : l'assistant peut appeler ces outils sans risque.
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


# --- Schémas de sortie (structurés : l'assistant reçoit du JSON typé) -------
class Passage(BaseModel):
    document: str = Field(description="titre du document")
    file_name: str
    page: str
    domain: str
    score: float | None
    text: str


class SearchResult(BaseModel):
    question: str
    passages: list[Passage]


class AnswerResult(BaseModel):
    question: str
    answer: str
    refused: bool = Field(description="vrai si l'information n'est pas dans la documentation")
    sources: list[Passage]


class Document(BaseModel):
    file_name: str
    title: str
    domain: str
    doc_type: str
    lang: str


# --- Accès au RAG -----------------------------------------------------------
_rag: RAG | None = None


def get_rag() -> RAG:
    """Charge l'index au premier appel (le serveur démarre ainsi instantanément)."""
    global _rag
    if _rag is None:
        with quiet_stdout():
            _rag = RAG()
            _rag.build_index(show_progress=False)
    return _rag


@contextlib.contextmanager
def quiet_stdout():
    """stdout porte le protocole MCP : tout affichage parasite des bibliothèques va sur stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def to_passage(s: Source) -> Passage:
    return Passage(
        document=s.title or s.file_name,
        file_name=s.file_name,
        page=s.page,
        domain=s.domain,
        score=round(s.score, 4) if s.score is not None else None,
        text=s.text,
    )


# --- Outils -----------------------------------------------------------------
@server.tool(title="Rechercher dans la documentation", annotations=READ_ONLY)
def search_docs(
    question: Annotated[str, Field(min_length=3, description="question ou mots-clés, en français ou en anglais")],
    top_k: Annotated[int, Field(ge=1, le=10, description="nombre d'extraits à renvoyer")] = 5,
    domain: Annotated[Domain | None, Field(description="limiter à un domaine : agro ou pharma")] = None,
) -> SearchResult:
    """Renvoie les extraits les plus pertinents (recherche hybride + reranker), avec document et page.

    Rapide et sans LLM : à préférer pour répondre soi-même en citant les sources.
    """
    with quiet_stdout():
        sources = get_rag().retrieve(question, top_k=top_k, domain=domain)
    return SearchResult(question=question, passages=[to_passage(s) for s in sources])


@server.tool(title="Poser une question au RAG", annotations=READ_ONLY)
def ask(
    question: Annotated[str, Field(min_length=3, description="question en langage naturel")],
    top_k: Annotated[int, Field(ge=1, le=10, description="nombre d'extraits donnés au LLM")] = 3,
    domain: Annotated[Domain | None, Field(description="limiter à un domaine : agro ou pharma")] = None,
) -> AnswerResult:
    """Réponse rédigée par le LLM local, uniquement à partir des documents, avec ses sources.

    Plus lent (plusieurs secondes). Si l'information est absente, refused vaut vrai.
    """
    with quiet_stdout():
        result = get_rag().ask(question, top_k=top_k, domain=domain)
    return AnswerResult(
        question=question,
        answer=result.answer,
        refused=is_refusal(result.answer),
        sources=[to_passage(s) for s in result.sources],
    )


@server.tool(title="Lister les documents", annotations=READ_ONLY)
def list_documents() -> list[Document]:
    """Liste les documents indexés : titre, domaine, type et langue."""
    sources = load_sources(get_config().docs_dir)
    return [Document(file_name=name, **meta) for name, meta in sources.items()]


if __name__ == "__main__":
    server.run()  # transport stdio
