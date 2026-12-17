"""Métriques d'évaluation du mini-RAG.

Trois niveaux, du plus objectif au plus « souple » :
1. Retrieval   : la bonne page est-elle dans les k premiers extraits ? (hit@k, MRR)
2. Réponse     : les faits clés attendus sont-ils présents ? Le modèle refuse-t-il
                 quand l'information n'existe pas (et seulement dans ce cas) ?
3. Juge LLM    : (optionnel) réponse correcte vs référence, et fidèle aux extraits.

Les fonctions 1 et 2 sont déterministes et testées (tests/test_evaluation.py).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

from .prompts import REFUSAL
from .rag import Source


# --- Jeu de questions ---------------------------------------------------------
@dataclass
class EvalItem:
    id: str
    category: str
    question: str
    answerable: bool
    reference: str
    key_facts: list[str]
    sources: list[dict]  # [{"file": "...", "pages": ["2", "3"]}]


def load_items(path) -> list[EvalItem]:
    with open(path, encoding="utf-8") as f:
        return [EvalItem(**json.loads(line)) for line in f if line.strip()]


# --- Normalisation ------------------------------------------------------------
def normalize(text: str) -> str:
    """Minuscules, sans accents, espaces compactés (« Débranchez » -> « debranchez »)."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.lower()).strip()


# --- 1. Retrieval ---------------------------------------------------------------
def is_relevant(source: Source, item: EvalItem) -> bool:
    return any(
        source.file_name == exp["file"] and source.page in exp["pages"] for exp in item.sources
    )


def first_relevant_rank(retrieved: list[Source], item: EvalItem) -> int | None:
    """Rang (1-indexé) du premier extrait pertinent, ou None."""
    for rank, src in enumerate(retrieved, start=1):
        if is_relevant(src, item):
            return rank
    return None


def hit_at_k(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


def is_unsupported(row: dict, top_k: int) -> bool:
    """Réponse donnée alors qu'aucune bonne page n'était dans les extraits fournis au LLM :
    elle vient de la « mémoire » du modèle, même si elle semble juste."""
    return row["answerable"] and not row["refused"] and not hit_at_k(row["rank"], top_k)


# --- 2. Réponse -------------------------------------------------------------------
_REFUSAL_MARKERS = [
    normalize(REFUSAL),
    "je ne trouve pas cette information",
    "ne figure pas dans",
    "n'est pas mentionne",
    "pas d'information",
    "aucune information",
]


def is_refusal(answer: str) -> bool:
    a = normalize(answer).replace("’", "'")
    return any(m in a for m in _REFUSAL_MARKERS)


def _fact_pattern(alternative: str) -> str:
    alt = normalize(alternative)
    # Un nombre seul ne doit pas matcher à l'intérieur d'un autre (« 6 » dans « 16 »)
    if re.fullmatch(r"[\d.,]+", alt):
        return rf"(?<![\d.,]){re.escape(alt)}(?![\d])"
    return re.escape(alt)


def fact_present(answer: str, fact: str) -> bool:
    """`fact` peut contenir des alternatives séparées par « | » (ex. « 2,8|2.8 »)."""
    a = normalize(answer)
    return any(re.search(_fact_pattern(alt), a) for alt in fact.split("|"))


def facts_score(answer: str, key_facts: list[str]) -> float:
    if not key_facts:
        return 1.0
    return sum(fact_present(answer, f) for f in key_facts) / len(key_facts)


# --- 3. Juge LLM (optionnel) ----------------------------------------------------
JUDGE_TEMPLATE = """Tu évalues un assistant de questions-réponses sur de la documentation technique.

Question : {question}
Réponse de référence : {reference}
Extraits fournis à l'assistant :
---
{context}
---
Réponse de l'assistant : {answer}

Évalue deux critères, chacun par 1 (oui) ou 0 (non) :
- "correct" : la réponse de l'assistant est-elle cohérente avec la réponse de référence (mêmes valeurs, pas de contradiction) ?
- "faithful" : tout ce qu'affirme l'assistant est-il appuyé par les extraits (aucune invention) ?

Réponds UNIQUEMENT en JSON : {{"correct": 0 ou 1, "faithful": 0 ou 1, "reason": "une phrase"}}"""


def judge(llm, question: str, reference: str, answer: str, sources: list[Source]) -> dict:
    """Juge LLM. `llm` est un LLM LlamaIndex (ex. Ollama(json_mode=True))."""
    context = "\n\n".join(f"[{s.file_name} p.{s.page}] {s.text[:1200]}" for s in sources)
    prompt = JUDGE_TEMPLATE.format(
        question=question, reference=reference, context=context, answer=answer
    )
    try:
        raw = llm.complete(prompt).text
    except Exception as exc:  # timeout, modèle absent… : on n'interrompt pas tout le run
        return {"correct": 0, "faithful": 0, "reason": f"erreur juge : {exc!r}"[:200], "error": True}
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return {
        "correct": int(bool(data.get("correct", 0))),
        "faithful": int(bool(data.get("faithful", 0))),
        "reason": str(data.get("reason", raw[:200])),
    }
