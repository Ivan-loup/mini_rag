"""
API REST (FastAPI) du mini-RAG.

Lancement :  uvicorn api:app --reload
Doc auto  :  http://127.0.0.1:8000/docs
Interface :  http://127.0.0.1:8000/ui  (après « npm run build » dans web/)
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_rag import RAG
from mini_rag.evaluation import is_refusal

rag: RAG | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global rag
    rag = RAG()
    rag.build_index()  # construit l'index au premier lancement s'il est vide
    yield


app = FastAPI(title="Assistant technique agro", version="0.2", lifespan=lifespan)


# --- Schémas (validation automatique des entrées / sorties par Pydantic) ----
class Question(BaseModel):
    question: str = Field(..., min_length=3, examples=["Quelle est la capacité du pasteurisateur FJ 15 ?"])
    top_k: int = Field(3, ge=1, le=10)
    domain: Literal["agro", "pharma"] | None = Field(None, description="filtre optionnel par domaine")


class SourceOut(BaseModel):
    file_name: str
    title: str
    domain: str
    page: str
    score: float | None
    extrait: str


class AnswerOut(BaseModel):
    answer: str
    refused: bool = Field(description="vrai si l'information n'est pas dans la documentation")
    sources: list[SourceOut]


# --- Endpoints --------------------------------------------------------------
@app.get("/health")
def health():
    """Vérifie que l'API tourne et que l'index n'est pas vide."""
    return {"status": "ok", "chunks_indexes": rag.chunk_count(), "llm": rag.config.llm_model}


@app.post("/ask", response_model=AnswerOut)
def ask(q: Question):
    if rag.chunk_count() == 0:
        raise HTTPException(status_code=503, detail="Index vide : aucun PDF indexé.")
    result = rag.ask(q.question, top_k=q.top_k, domain=q.domain)
    return AnswerOut(
        answer=result.answer,
        refused=is_refusal(result.answer),
        sources=[
            SourceOut(
                file_name=s.file_name, title=s.title, domain=s.domain, page=s.page, score=s.score, extrait=s.text[:300]
            )
            for s in result.sources
        ],
    )


# --- Interface web TypeScript (web/), servie si elle a été construite --------
WEB_DIST = Path(__file__).parent / "web" / "dist"
if WEB_DIST.is_dir():
    app.mount("/ui", StaticFiles(directory=WEB_DIST, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui/")
