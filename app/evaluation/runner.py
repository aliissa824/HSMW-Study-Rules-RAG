"""Run every retrieval mode on the labeled questions and write a comparison report.

Question file (JSON Lines), one object per line:
  {"id": "q001",
   "question": "Wie oft kann ich eine nicht bestandene Modulprüfung wiederholen?",
   "relevant": [{"doc_id": "po-ba-angewandte-mathematik", "section_id": "§ 4"}],
   "program": "Angewandte Mathematik (B.Sc.)",  # what the student would pick on the page
   "expected": "einmal, innerhalb eines Jahres", # written before looking at any answer
   "category": "paraphrase"}          # optional: keyword | paraphrase | english | multi_section ...
"any_of": true means that finding one of the relevant sections is enough.
Ids ending in "-en" and "-de" are the same question in two languages.
"relevant": [] marks a question no regulation answers. The search evaluation skips those.
"""

import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.evaluation.metrics import (
    Key,
    bootstrap_ci,
    dedupe,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from app.retrieval.retriever import Retriever

KS = (1, 3, 5, 10)


@dataclass
class Question:
    id: str
    question: str
    relevant: set[Key]
    category: str = "general"
    program: str | None = None
    expected: str = ""
    any_of: bool = False


def load_questions(path: str | Path) -> list[Question]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            row = json.loads(line)
            try:
                relevant = {(r["doc_id"], r["section_id"]) for r in row["relevant"]}
                questions.append(
                    Question(
                        row["id"], row["question"], relevant, row.get("category", "general"),
                        row.get("program"), row.get("expected", ""), row.get("any_of", False),
                    )
                )
            except KeyError as e:
                raise ValueError(f"line {line_no}: field {e} is missing") from e
    return questions


def base_id(question_id: str) -> str:
    """final07-de and final07-en -> final07"""
    return question_id.removesuffix("-en").removesuffix("-de")


def language_table(results: list[dict]) -> list[str]:
    """Does a student get the same result in English and in German?"""
    lines = ["", "## Same question in two languages: right § in the top 5", ""]
    lines += ["| Mode | both | only English | only German | neither |", "|---|---|---|---|---|"]
    for r in results:
        found = {q["id"]: q["hit@5"] > 0 for q in r["per_question"]}
        both = [b for b in {base_id(i) for i in found} if f"{b}-en" in found and f"{b}-de" in found]
        pairs = [(found[f"{b}-en"], found[f"{b}-de"]) for b in both]
        counts = [pairs.count(p) for p in ((True, True), (True, False), (False, True), (False, False))]
        lines.append(f"| {r['mode']} | " + " | ".join(map(str, counts)) + " |")
    return lines


def evaluate_mode(
    retriever: Retriever, questions: list[Question], mode: str, depth: int = 20, use_program: bool = True
) -> dict:
    per_question = []
    latencies = []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q.question, mode=mode, top_k=depth, program=q.program if use_program else None)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = dedupe([(h.doc_id, h.section_id) for h in hits])
        row = {"id": q.id, "category": q.category, "top3": [f"{d}/{s}" for d, s in ranked[:3]]}
        for k in KS:
            row[f"hit@{k}"] = hit_at_k(ranked, q.relevant, k)
            row[f"recall@{k}"] = row[f"hit@{k}"] if q.any_of else recall_at_k(ranked, q.relevant, k)
        row["mrr@10"] = mrr_at_k(ranked, q.relevant, 10)
        row["ndcg@10"] = ndcg_at_k(ranked, q.relevant, 10)
        per_question.append(row)

    def mean(metric: str, rows=per_question) -> float:
        return statistics.fmean(r[metric] for r in rows) if rows else 0.0

    summary = {f"recall@{k}": mean(f"recall@{k}") for k in KS}
    summary["hit@1"] = mean("hit@1")
    summary["mrr@10"] = mean("mrr@10")
    summary["ndcg@10"] = mean("ndcg@10")
    # the two language versions of a question are not independent, so they count as one here
    by_question: dict[str, list[float]] = defaultdict(list)
    for r in per_question:
        by_question[base_id(r["id"])].append(r["mrr@10"])
    summary["mrr@10_ci95"] = bootstrap_ci([statistics.fmean(v) for v in by_question.values()])
    summary["latency_ms_p50"] = statistics.median(latencies) if latencies else 0.0

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in per_question:
        by_cat[r["category"]].append(r)
    summary["by_category"] = {
        cat: {"n": len(rows), "recall@5": mean("recall@5", rows), "mrr@10": mean("mrr@10", rows)}
        for cat, rows in sorted(by_cat.items())
    }
    return {"mode": mode, "summary": summary, "per_question": per_question}


def to_markdown(results: list[dict], n_questions: int, config: dict, no_program: dict | None = None) -> str:
    lines = [
        f"# Retrieval evaluation – {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"{n_questions} labeled questions. Relevance is judged per section (§). "
        + ", ".join(f"{k}={v}" for k, v in config.items()),
        "",
        "| Mode | Hit@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 (95% CI) | nDCG@10 | p50 latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    best = max(r["summary"]["mrr@10"] for r in results)
    for r in results:
        s = r["summary"]
        lo, hi = s["mrr@10_ci95"]
        mrr = f"{s['mrr@10']:.3f} ({lo:.2f}–{hi:.2f})"
        if s["mrr@10"] == best:
            mrr = f"**{mrr}**"
        lines.append(
            f"| {r['mode']} | {s['hit@1']:.3f} | {s['recall@3']:.3f} | {s['recall@5']:.3f} | "
            f"{s['recall@10']:.3f} | {mrr} | {s['ndcg@10']:.3f} | {s['latency_ms_p50']:.0f} ms |"
        )

    if no_program:
        known = next(r for r in results if r["mode"] == no_program["mode"])["summary"]
        lines += ["", f"## Does it help to know the program? ({no_program['mode']})", ""]
        lines += ["| Search in | Hit@1 | Recall@5 | MRR@10 |", "|---|---|---|---|"]
        for label, s in (("the student's program", known), ("all programs", no_program["summary"])):
            lines.append(f"| {label} | {s['hit@1']:.3f} | {s['recall@5']:.3f} | {s['mrr@10']:.3f} |")

    categories = sorted({c for r in results for c in r["summary"]["by_category"]})
    if len(categories) > 1:
        lines += ["", "## MRR@10 by question type", ""]
        lines.append("| Mode | " + " | ".join(categories) + " |")
        lines.append("|---|" + "---|" * len(categories))
        for r in results:
            bc = r["summary"]["by_category"]
            cells = [f"{bc[c]['mrr@10']:.3f} (n={bc[c]['n']})" if c in bc else "–" for c in categories]
            lines.append(f"| {r['mode']} | " + " | ".join(cells) + " |")

    ids = {q["id"] for q in results[0]["per_question"]}
    if any(i.endswith("-en") and f"{base_id(i)}-de" in ids for i in ids):
        lines += language_table(results)

    lines += ["", "## Questions every mode missed in the top 5", ""]
    missed = None
    for r in results:
        ids = {q["id"] for q in r["per_question"] if q["recall@5"] == 0}
        missed = ids if missed is None else missed & ids
    lines += [f"- {qid}" for qid in sorted(missed or [])] or ["- none"]
    return "\n".join(lines) + "\n"


def run_evaluation(
    retriever: Retriever,
    questions_path: str | Path,
    modes: list[str],
    out_dir: str | Path = "results",
    config: dict | None = None,
) -> Path:
    questions = [q for q in load_questions(questions_path) if q.relevant]
    results = [evaluate_mode(retriever, questions, m) for m in modes]
    main_mode = "hybrid_10" if "hybrid_10" in modes else modes[0]
    no_program = None
    if any(q.program for q in questions):
        no_program = evaluate_mode(retriever, questions, main_mode, use_program=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    (out_dir / f"retrieval_{stamp}.json").write_text(
        json.dumps({"with_program": results, "without_program": no_program}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path = out_dir / f"retrieval_{stamp}.md"
    md_path.write_text(to_markdown(results, len(questions), config or {}, no_program), encoding="utf-8")
    return md_path
