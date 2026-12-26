"""Draft evaluation questions with the LLM so you do not start from an empty file.

IMPORTANT: these are only drafts. Read every one, fix or delete it, and add your own questions
(especially realistic, vague student questions). A test set the model wrote for itself is too easy.
Mark in the README that questions were LLM-drafted and manually checked.
"""

import json
import random
from pathlib import Path

from sqlalchemy import select

from app.db import Chunk, Document

PROMPT = """Hier ist ein Abschnitt aus einer Prüfungsordnung der Hochschule Mittweida.

{text}

Schreibe 2 Fragen, die eine Studentin oder ein Student wirklich stellen würde und die dieser Abschnitt beantwortet:
1. eine Frage mit anderen Worten als im Text (keine Fachbegriffe aus dem Text kopieren)
2. eine Frage auf Englisch
Gib nur JSON zurück: {{"paraphrase": "...", "english": "..."}}"""


def draft_questions(session_factory, chat, out_path: str | Path, n_sections: int = 30, seed: int = 7) -> Path:
    with session_factory() as session:
        chunks = session.scalars(select(Chunk).where(Chunk.word_count >= 40)).all()
        programs = {d.id: d.program for d in session.scalars(select(Document))}

    # one chunk per section, then a random sample of sections
    by_section: dict[tuple[str, str], Chunk] = {}
    for c in chunks:
        by_section.setdefault((c.document_id, c.section_id), c)
    keys = sorted(by_section)
    random.Random(seed).shuffle(keys)

    out_path = Path(out_path)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// DRAFT – review every line before using it for evaluation\n")
        for doc_id, section_id in keys[:n_sections]:
            chunk = by_section[(doc_id, section_id)]
            res = chat.complete([{"role": "user", "content": PROMPT.format(text=chunk.text[:3000])}])
            try:
                text = res.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
                drafted = json.loads(text)
            except json.JSONDecodeError:
                continue
            for category in ("paraphrase", "english"):
                if drafted.get(category):
                    n += 1
                    row = {
                        "id": f"d{n:03d}",
                        "question": drafted[category],
                        "relevant": [{"doc_id": doc_id, "section_id": section_id}],
                        "category": category,
                        "program": programs.get(doc_id),
                        "expected": "",  # fill this in yourself while you check the question
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path
