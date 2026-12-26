"""Grade the finished answers, not only the search.

1. run_answers()   asks the bot every question and writes a table (CSV) with the expected answer next to it
2. you             fill in the column "grade": complete | incomplete | wrong | declined
3. grade_report()  counts the grades

A person grades, not an LLM: an LLM judge can share the blind spots of the bot it judges.
"""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from app.answer import AnswerService
from app.evaluation.runner import load_questions

GRADES = ("complete", "incomplete", "wrong", "declined")
COLUMNS = ["id", "program", "question", "expected", "answer", "cited", "right_section_cited", "grade", "note"]


def run_answers(service: AnswerService, questions_path: str | Path, out_dir: str | Path = "results") -> Path:
    rows = []
    for q in load_questions(questions_path):
        r = service.ask(q.question, program=q.program, started_before=False)
        cited = {(h.doc_id, h.section_id) for h in r.hits if h.chunk_id in {c.chunk_id for c in r.citations}}
        rows.append({
            "id": q.id,
            "program": q.program,
            "question": q.question,
            "expected": q.expected,
            "answer": r.answer,
            "cited": ", ".join(sorted(section for _, section in cited)),
            "right_section_cited": ("yes" if cited & q.relevant else "no") if q.relevant else "",
            "grade": "" if r.answered else "declined",  # code can see this one, the rest is your job
            "note": "",
        })
        print(f"{q.id}: {'answered' if r.answered else 'declined'}", flush=True)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"answers_{Path(questions_path).stem}_{datetime.now():%Y%m%d-%H%M}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # -sig and ";" so that German Excel opens it
        writer = csv.DictWriter(f, COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_grades(path: str | Path) -> list[dict]:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel may save in the old Windows encoding
        text = raw.decode("cp1252")
    delimiter = ";" if ";" in text.splitlines()[0] else ","
    rows = list(csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter))
    for r in rows:
        r["grade"] = (r["grade"] or "").strip().lower()
    open_ids = [r["id"] for r in rows if r["grade"] not in GRADES]
    if open_ids:
        raise ValueError(f"no valid grade ({', '.join(GRADES)}) for: {', '.join(open_ids)}")
    return rows


def grade_report(path: str | Path) -> str:
    rows = read_grades(path)
    on_topic = [r for r in rows if r["right_section_cited"]]
    off_topic = [r for r in rows if not r["right_section_cited"]]
    good = sum(r["grade"] == "complete" for r in on_topic) + sum(r["grade"] == "declined" for r in off_topic)

    lines = [f"# Answer grades: {Path(path).stem}", "", f"**{good} of {len(rows)} good** (graded by hand)", ""]
    lines += ["| Questions | " + " | ".join(GRADES) + " |", "|---|---|---|---|---|"]
    groups = {"the regulations answer": on_topic, "they cannot answer (declined = right)": off_topic}
    for lang, name in (("-en", "English only"), ("-de", "German only")):
        subset = [r for r in on_topic if r["id"].endswith(lang)]
        if subset:
            groups[name] = subset
    for name, group in groups.items():
        counts = Counter(r["grade"] for r in group)
        lines.append(f"| {name} | " + " | ".join(str(counts[g]) for g in GRADES) + " |")

    cited = sum(r["right_section_cited"] == "yes" for r in on_topic)
    lines += ["", f"Right § cited: {cited} of {len(on_topic)}", "", "## Not good", ""]
    for r in rows:
        if r["grade"] != ("complete" if r["right_section_cited"] else "declined"):
            lines.append(f"- {r['id']} **{r['grade']}**: {r['question']} {r['note'] or ''}".rstrip())
    return "\n".join(lines) + "\n"
