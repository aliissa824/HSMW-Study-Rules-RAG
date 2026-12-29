"""Training data for LoRA: the LLM writes student questions for every § of every regulation.

Questions that are too close to a practice or final question are thrown away, otherwise the test would
only show that the model remembers its training. The program can be stopped and started again: it only
asks for the chunks that are still missing.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select

from app.db import Chunk, Document
from app.evaluation.runner import load_questions

MAX_SIMILARITY = 0.8  # cosine similarity to a test question
MIN_WORDS = 40

PROMPT = """Hier ist ein Abschnitt aus der Prüfungsordnung einer Hochschule.

{text}

Schreibe 6 kurze Fragen, die Studierende wirklich eintippen würden und die DIESER Abschnitt beantwortet:
3 auf Deutsch und 3 auf Englisch. Jede Frage soll etwas anderes fragen.
- Alltagssprache, nicht die Fachwörter aus dem Abschnitt. Statt "fristgerecht einreichen" lieber "rechtzeitig abgeben".
- Kein Paragraf, keine Hochschule und kein Studiengang in der Frage.
Gib nur JSON zurück: {{"de": ["...", "...", "..."], "en": ["...", "...", "..."]}}"""


def parse_reply(text: str) -> list[tuple[str, str]]:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        data = json.loads(text)
        return [(lang, q.strip()) for lang in ("de", "en") for q in data[lang] if q.strip()]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return []


def write_training_data(session_factory, chat, embedder, test_files: list[str], folder: str | Path) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "train.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["chunk_id"] for line in out.read_text(encoding="utf-8").splitlines()}

    with session_factory() as session:
        programs = {d.id: d.program for d in session.scalars(select(Document))}
        chunks = session.scalars(select(Chunk).order_by(Chunk.document_id, Chunk.chunk_index)).all()

    # the text the models search in (stays local, like the PDFs)
    with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            row = {"chunk_id": c.id, "doc_id": c.document_id, "section_id": c.section_id,
                   "program": programs[c.document_id], "text": c.text}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    test_vectors = embedder.embed_texts([q.question for file in test_files for q in load_questions(file)])
    todo = [c for c in chunks if c.section_id.startswith("§") and c.word_count >= MIN_WORDS and c.id not in done]

    def ask(chunk: Chunk) -> list[tuple[str, str]]:
        try:
            return parse_reply(chat.complete([{"role": "user", "content": PROMPT.format(text=chunk.text)}]).text)
        except Exception as e:  # one bad answer should not stop the whole run
            print(f"skipped {chunk.id}: {type(e).__name__}")
            return []

    counts = {"kept": 0, "too close to a test question": 0, "chunks without questions": 0}
    with ThreadPoolExecutor(4) as pool, open(out, "a", encoding="utf-8") as f:
        for n, (chunk, questions) in enumerate(zip(todo, pool.map(ask, todo), strict=True), start=1):
            if not questions:
                counts["chunks without questions"] += 1
                continue
            for (lang, question), v in zip(questions, embedder.embed_texts([q for _, q in questions]), strict=True):
                # Azure vectors have length 1, so the dot product is the cosine similarity
                if max(sum(a * b for a, b in zip(v, t, strict=True)) for t in test_vectors) >= MAX_SIMILARITY:
                    counts["too close to a test question"] += 1
                    continue
                row = {"question": question, "lang": lang, "chunk_id": chunk.id}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["kept"] += 1
            f.flush()
            if n % 25 == 0:
                print(f"{n} of {len(todo)} chunks", flush=True)
    return counts
