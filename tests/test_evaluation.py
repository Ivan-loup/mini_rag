"""Tests des métriques d'évaluation (déterministes, sans Ollama)."""

from pathlib import Path

from mini_rag.evaluation import (
    EvalItem,
    fact_present,
    facts_score,
    first_relevant_rank,
    hit_at_k,
    is_refusal,
    is_unsupported,
    load_items,
    reciprocal_rank,
)
from mini_rag.prompts import REFUSAL
from mini_rag.rag import Source

ROOT = Path(__file__).resolve().parent.parent


def _item(**kw) -> EvalItem:
    base = dict(
        id="t",
        category="fait",
        question="?",
        answerable=True,
        reference="",
        key_facts=[],
        sources=[{"file": "a.pdf", "pages": ["2", "40"]}],
    )
    return EvalItem(**{**base, **kw})


def _src(file, page) -> Source:
    return Source(file_name=file, page=page, score=0.5, text="")


def test_first_relevant_rank():
    item = _item()
    retrieved = [_src("b.pdf", "2"), _src("a.pdf", "3"), _src("a.pdf", "40")]
    assert first_relevant_rank(retrieved, item) == 3
    assert first_relevant_rank([_src("b.pdf", "2")], item) is None


def test_hit_and_rr():
    assert hit_at_k(3, 3) and not hit_at_k(4, 3) and not hit_at_k(None, 3)
    assert reciprocal_rank(2) == 0.5 and reciprocal_rank(None) == 0.0


def test_fact_number_boundaries():
    assert fact_present("Le poids net est de 6 kg.", "6")
    assert not fact_present("Durée : 16 minutes.", "6")
    assert not fact_present("Puissance 2,85 kW", "2,8")
    assert fact_present("Puissance 2.8 kW", "2,8|2.8")


def test_fact_accents_and_case():
    assert fact_present("Débranchez l'appareil", "debranch")
    assert facts_score("Entre 20 °C et 99 °C", ["20", "99"]) == 1.0
    assert facts_score("Jusqu'à 99 °C", ["20", "99"]) == 0.5


def test_refusal_detection():
    assert is_refusal(REFUSAL)
    assert is_refusal("« Je ne trouve pas cette information dans la documentation. »")
    assert not is_refusal("La capacité est de 14 litres.")


def test_questions_file_is_valid():
    items = load_items(ROOT / "eval" / "questions.jsonl")
    assert len(items) >= 20
    assert len({it.id for it in items}) == len(items), "ids en double"
    for it in items:
        if it.answerable:
            assert it.sources and it.key_facts, it.id
        else:
            assert not it.sources, it.id


def test_unsupported_answer():
    row = dict(answerable=True, refused=False, rank=None)
    assert is_unsupported(row, 3)
    assert is_unsupported({**row, "rank": 5}, 3)
    assert not is_unsupported({**row, "rank": 2}, 3)
    assert not is_unsupported({**row, "refused": True}, 3)
    assert not is_unsupported({**row, "answerable": False}, 3)
