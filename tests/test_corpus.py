"""Cohérence entre le corpus (docs/sources.csv), les PDF et le jeu de questions."""

import csv
from pathlib import Path

import pytest

from mini_rag.evaluation import load_items
from mini_rag.rag import SOURCE_FIELDS, load_sources

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

with (DOCS / "sources.csv").open(encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))


def test_sources_rows_are_complete():
    files = [r["file"] for r in ROWS]
    assert len(files) == len(set(files)), "fichier en double dans sources.csv"
    for r in ROWS:
        assert r["domain"] in {"agro", "pharma"}, r["file"]
        assert r["doc_type"] in {"manuel", "referentiel"}, r["file"]
        assert r["title"], r["file"]


def test_load_sources_exposes_only_public_fields():
    meta = load_sources(DOCS)
    assert set(meta) == {r["file"] for r in ROWS}
    assert all(set(m) == set(SOURCE_FIELDS) for m in meta.values())


def test_every_pdf_on_disk_is_declared():
    declared = {r["file"] for r in ROWS}
    undeclared = [p.name for p in DOCS.glob("*.pdf") if p.name not in declared]
    assert not undeclared, f"PDF absents de sources.csv : {undeclared}"


def test_questions_reference_declared_files():
    declared = {r["file"] for r in ROWS}
    for item in load_items(ROOT / "eval" / "questions.jsonl"):
        for src in item.sources:
            assert src["file"] in declared, f"{item.id} : {src['file']}"


def test_expected_pages_exist_in_pdfs():
    """Une page attendue inexistante fausserait hit@k sans bruit : on la vérifie."""
    pypdf = pytest.importorskip("pypdf")
    labels_cache: dict[str, set[str]] = {}
    for item in load_items(ROOT / "eval" / "questions.jsonl"):
        for src in item.sources:
            path = DOCS / src["file"]
            if not path.exists():
                pytest.skip(f"{src['file']} non téléchargé (scripts/download_docs.py)")
            if src["file"] not in labels_cache:
                labels_cache[src["file"]] = set(pypdf.PdfReader(path).page_labels)
            missing = set(src["pages"]) - labels_cache[src["file"]]
            assert not missing, f"{item.id} : pages {missing} absentes de {src['file']}"
