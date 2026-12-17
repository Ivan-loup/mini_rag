"""
Banc d'évaluation du mini-RAG.

Exemples :
    python eval/run_eval.py --label baseline
    python eval/run_eval.py --label baseline --judge            # + juge LLM
    MINI_RAG_LLM_MODEL=mistral python eval/run_eval.py --label mistral
    MINI_RAG_TOP_K=5 python eval/run_eval.py --label top5

Chaque run écrit eval/results/<date>_<label>.json (détail) et .md (rapport),
et ajoute une ligne à eval/results/history.csv pour comparer les configurations.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mini_rag import RAG  # noqa: E402
from mini_rag.evaluation import (  # noqa: E402
    facts_score,
    first_relevant_rank,
    hit_at_k,
    is_refusal,
    is_unsupported,
    judge,
    load_items,
    reciprocal_rank,
)

RESULTS_DIR = ROOT / "eval" / "results"
RETRIEVE_K = 10  # profondeur de recherche pour hit@k / MRR


def mean(values) -> float:
    values = list(values)
    return statistics.mean(values) if values else float("nan")


def run(args) -> dict:
    rag = RAG()
    rag.build_index(show_progress=False)
    cfg = rag.config
    top_k = args.top_k or cfg.top_k
    items = load_items(args.questions)
    if args.ids:
        items = [it for it in items if it.id in args.ids.split(",")]

    judge_llm = None
    if args.judge:
        from llama_index.llms.ollama import Ollama

        judge_llm = Ollama(
            model=args.judge_model or cfg.llm_model,
            base_url=args.judge_url or cfg.ollama_url,
            request_timeout=cfg.request_timeout,
            temperature=0.0,
            json_mode=True,
            context_window=4096,  # limite la RAM (sinon Ollama réserve 32k tokens de contexte)
        )

    rows = []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {item.id} — {item.question}", flush=True)

        # 1) Retrieval seul (profondeur RETRIEVE_K)
        retrieved = rag.retrieve(item.question, top_k=RETRIEVE_K)
        rank = first_relevant_rank(retrieved, item) if item.answerable else None

        # 2) Réponse complète (top_k de la config)
        t0 = time.perf_counter()
        result = rag.ask(item.question, top_k=top_k)
        latency = time.perf_counter() - t0
        refused = is_refusal(result.answer)

        row = {
            "id": item.id,
            "category": item.category,
            "question": item.question,
            "answerable": item.answerable,
            "reference": item.reference,
            "answer": result.answer,
            "sources": [f"{s.file_name} p.{s.page} ({s.score:.2f})" for s in result.sources],
            "rank": rank,
            "refused": refused,
            "latency_s": round(latency, 2),
        }
        if item.answerable:
            row["facts"] = facts_score(result.answer, item.key_facts)
            row["ok"] = (not refused) and row["facts"] == 1.0
        else:
            row["ok"] = refused

        if judge_llm and item.answerable and not refused:
            row["judge"] = judge(judge_llm, item.question, item.reference, result.answer, result.sources)

        print(f"    -> {'OK ' if row['ok'] else 'KO '} rang={rank} | {result.answer[:110]!r}", flush=True)
        rows.append(row)

    return {
        "label": args.label,
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "config": config_dict(cfg, top_k, args),
        "metrics": compute_metrics(rows, top_k),
        "rows": rows,
    }


def config_dict(cfg, top_k, args) -> dict:
    return {
        "retrieval": cfg.retrieval,
        "reranker": cfg.reranker or None,
        "candidates": cfg.candidates,
        "llm_model": cfg.llm_model,
        "embed_model": cfg.embed_model,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "top_k": top_k,
        "judge_model": (args.judge_model or cfg.llm_model) if args.judge else None,
        "judge_url": (args.judge_url or cfg.ollama_url) if args.judge else None,
    }


def compute_metrics(rows: list[dict], top_k: int) -> dict:
    ans = [r for r in rows if r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    unans = [r for r in rows if not r["answerable"]]
    m = {
        "n_questions": len(rows),
        "hit@1": mean(hit_at_k(r["rank"], 1) for r in ans),
        "hit@3": mean(hit_at_k(r["rank"], 3) for r in ans),
        "hit@5": mean(hit_at_k(r["rank"], 5) for r in ans),
        "mrr@10": mean(reciprocal_rank(r["rank"]) for r in ans),
        "facts_accuracy": mean(r["facts"] for r in ans),
        "false_refusal_rate": mean(r["refused"] for r in ans),
        "correct_refusal_rate": mean(r["refused"] for r in unans),
        "unsupported_answer_rate": mean(is_unsupported(r, top_k) for r in answered),
        "overall_ok": mean(r["ok"] for r in rows),
        "latency_p50_s": statistics.median(r["latency_s"] for r in rows) if rows else float("nan"),
    }
    judged = [r["judge"] for r in ans if "judge" in r]
    if judged:
        m["judge_correct"] = mean(j["correct"] for j in judged)
        m["judge_faithful"] = mean(j["faithful"] for j in judged)

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["ok"])
    m["by_category"] = {c: mean(v) for c, v in sorted(by_cat.items())}
    return m


# --- Mode recherche seule (rapide, déterministe, sans LLM) --------------------
def run_retrieval_only(args) -> None:
    rag = RAG()
    rag.build_index(show_progress=False)
    cfg = rag.config
    items = [it for it in load_items(args.questions) if it.answerable]
    if args.ids:
        items = [it for it in items if it.id in args.ids.split(",")]

    ranks, times = {}, []
    for item in items:
        t0 = time.perf_counter()
        retrieved = rag.retrieve(item.question, top_k=RETRIEVE_K)
        times.append(time.perf_counter() - t0)
        ranks[item.id] = first_relevant_rank(retrieved, item)

    r = list(ranks.values())
    row = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "label": args.label,
        "n_questions": len(r),
        "retrieval": cfg.retrieval,
        "reranker": cfg.reranker or "",
        "candidates": cfg.candidates,
        "chunk_size": cfg.chunk_size,
        **{f"hit@{k}": round(mean(hit_at_k(x, k) for x in r), 3) for k in (1, 3, 5, 10)},
        "mrr@10": round(mean(reciprocal_rank(x) for x in r), 3),
        "latency_p50_s": round(statistics.median(times), 2),
        "ranks": " ".join(f"{i}:{x or '-'}" for i, x in ranks.items()),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "retrieval_history.csv"
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            w.writeheader()
        w.writerow(row)

    misses = [i for i, x in ranks.items() if not hit_at_k(x, 3)]
    print(
        f"{args.label}: hit@1 {pct(row['hit@1'])} · hit@3 {pct(row['hit@3'])} · hit@5 {pct(row['hit@5'])} · "
        f"hit@10 {pct(row['hit@10'])} · MRR {row['mrr@10']:.2f} · {row['latency_p50_s']} s/question"
    )
    missed = ", ".join(f"{i} ({ranks[i] or '>10'})" for i in misses) or "aucune"
    print(f"  hors top-3 : {missed}")


# --- Sorties ----------------------------------------------------------------------
def pct(x) -> str:
    return "—" if x != x else f"{100 * x:.0f} %"  # x != x : NaN


def to_markdown(report: dict, label: str) -> str:
    c, m = report["config"], report["metrics"]
    lines = [
        f"# Évaluation mini-RAG — {label}",
        "",
        f"*{report.get('date', '')}* · {m['n_questions']} questions · recherche `{c.get('retrieval', 'vector')}`"
        f"{' + reranker `' + c['reranker'] + '`' if c.get('reranker') else ''} · LLM `{c['llm_model']}` · embeddings `{c['embed_model']}` · "
        f"chunks {c['chunk_size']}/{c['chunk_overlap']} · top-k {c['top_k']}",
        "",
        "## Synthèse",
        "",
        "| Métrique | Valeur | Ce que ça mesure |",
        "|---|---|---|",
        f"| hit@1 / hit@3 / hit@5 | {pct(m['hit@1'])} / {pct(m['hit@3'])} / {pct(m['hit@5'])} | la bonne page est dans les k premiers extraits |",
        f"| MRR@10 | {m['mrr@10']:.2f} | rang moyen de la bonne page (1 = toujours en tête) |",
        f"| Faits clés présents | {pct(m['facts_accuracy'])} | la réponse contient les valeurs attendues |",
        f"| Refus à tort | {pct(m['false_refusal_rate'])} | « je ne trouve pas » alors que l'info existe |",
        f"| Refus corrects | {pct(m['correct_refusal_rate'])} | « je ne trouve pas » quand l'info n'existe pas |",
        f"| Réponses non sourcées ⚠️ | {pct(m['unsupported_answer_rate'])} | réponse donnée sans la bonne page dans les extraits (« de mémoire ») |",
    ]
    if "judge_correct" in m:
        lines += [
            f"| Juge : correct | {pct(m['judge_correct'])} | cohérent avec la référence (juge `{c['judge_model']}`) |",
            f"| Juge : fidèle | {pct(m['judge_faithful'])} | appuyé par les extraits, sans invention |",
        ]
    lines += [
        f"| **Score global** | **{pct(m['overall_ok'])}** | question traitée correctement |",
        f"| Latence médiane | {m['latency_p50_s']:.1f} s | temps de réponse (CPU/GPU local) |",
        "",
        "## Par catégorie",
        "",
        "| Catégorie | Score |",
        "|---|---|",
        *[f"| {cat} | {pct(v)} |" for cat, v in m["by_category"].items()],
        "",
        "## Détail",
        "",
        "✅ correct · ❌ incorrect · ⚠️ répondu sans source pertinente",
        "",
        "| | id | Rang bonne page | Réponse |",
        "|---|---|---|---|",
    ]
    for r in report["rows"]:
        answer = r["answer"].replace("\n", " ").replace("|", "/")
        rank = "n/a" if not r["answerable"] else (r["rank"] or "> 10")
        flag = ("✅" if r["ok"] else "❌") + (" ⚠️" if is_unsupported(r, c["top_k"]) else "")
        lines.append(f"| {flag} | {r['id']} | {rank} | {answer[:160]} |")
    return "\n".join(lines) + "\n"


HISTORY_FIELDS = [
    "date",
    "label",
    "n_questions",
    "retrieval",
    "reranker",
    "llm_model",
    "embed_model",
    "chunk_size",
    "top_k",
    "hit@1",
    "hit@3",
    "mrr@10",
    "facts_accuracy",
    "false_refusal_rate",
    "correct_refusal_rate",
    "unsupported_answer_rate",
    "judge_correct",
    "judge_faithful",
    "overall_ok",
    "latency_p50_s",
]


def write_report(report: dict, stem: str) -> Path:
    (RESULTS_DIR / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = RESULTS_DIR / f"{stem}.md"
    md_path.write_text(to_markdown(report, report["label"]), encoding="utf-8")
    return md_path


def rebuild_history() -> None:
    """Régénère history.csv à partir de tous les rapports JSON (une ligne par run)."""
    with (RESULTS_DIR / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        for path in sorted(RESULTS_DIR.glob("*.json")):
            rep = json.loads(path.read_text(encoding="utf-8"))
            m, c = rep["metrics"], rep["config"]
            w.writerow(
                {
                    "date": rep.get("date", ""),
                    "label": rep.get("label", ""),
                    "n_questions": m["n_questions"],
                    "retrieval": c.get("retrieval", "vector"),
                    "reranker": c.get("reranker") or "",
                    **{k: c[k] for k in ("llm_model", "embed_model", "chunk_size", "top_k")},
                    **{
                        k: (round(m[k], 3) if isinstance(m.get(k), float) else m.get(k, "")) for k in HISTORY_FIELDS[9:]
                    },
                }
            )


def save(report: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = write_report(report, f"{datetime.now():%Y%m%d-%H%M}_{report['label']}")
    rebuild_history()
    return md_path


def rescore() -> None:
    """Recalcule métriques et rapports de tous les runs existants, sans rappeler le LLM."""
    for path in sorted(RESULTS_DIR.glob("*.json")):
        rep = json.loads(path.read_text(encoding="utf-8"))
        stem = path.stem
        rep.setdefault("label", stem.split("_", 1)[1])
        rep.setdefault("date", datetime.strptime(stem.split("_", 1)[0], "%Y%m%d-%H%M").strftime("%Y-%m-%d %H:%M"))
        rep["config"].setdefault("retrieval", "vector")
        rep["config"].setdefault("reranker", None)
        rep["metrics"] = compute_metrics(rep["rows"], rep["config"]["top_k"])
        write_report(rep, stem)
        print(f"recalculé : {stem}")
    rebuild_history()


def main():
    p = argparse.ArgumentParser(description="Évalue le mini-RAG sur un jeu de questions de référence.")
    p.add_argument("--label", default="run", help="nom du run (ex. baseline, reranker)")
    p.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    p.add_argument("--top-k", type=int, default=None, help="surcharge le top_k de la config")
    p.add_argument("--judge", action="store_true", help="active le juge LLM (plus lent)")
    p.add_argument("--judge-model", default=None, help="modèle Ollama du juge (défaut : le LLM du RAG)")
    p.add_argument(
        "--judge-url",
        default=os.environ.get("MINI_RAG_JUDGE_URL"),
        help="URL d'un autre serveur Ollama pour le juge (ex. http://192.168.1.20:11434)",
    )
    p.add_argument("--ids", default=None, help="sous-ensemble d'ids séparés par des virgules")
    p.add_argument(
        "--retrieval-only", action="store_true", help="mesure seulement la recherche (hit@k, MRR) : rapide, sans LLM"
    )
    p.add_argument(
        "--rescore",
        action="store_true",
        help="recalcule les rapports existants (nouvelles métriques) sans relancer le LLM",
    )
    args = p.parse_args()

    # Console Windows (cp1252) : évite un plantage sur un caractère non représentable
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.rescore:
        rescore()
        return
    if args.retrieval_only:
        run_retrieval_only(args)
        return

    report = run(args)
    md_path = save(report)
    m = report["metrics"]
    print(
        f"\nhit@3 {pct(m['hit@3'])} · MRR {m['mrr@10']:.2f} · faits {pct(m['facts_accuracy'])} · "
        f"refus corrects {pct(m['correct_refusal_rate'])} · refus à tort {pct(m['false_refusal_rate'])} · "
        f"non sourcées {pct(m['unsupported_answer_rate'])} · "
        f"global {pct(m['overall_ok'])}"
    )
    print(f"Rapport : {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
