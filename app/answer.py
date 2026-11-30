"""Retrieve -> build a numbered context -> ask the LLM -> keep only the citations it really used."""

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from app.retrieval.retriever import Hit, Retriever

NO_ANSWER_DE = "Dazu finde ich in den vorliegenden Dokumenten keine Angabe."

SYSTEM_PROMPT = f"""Du bist ein Assistent für Studien- und Prüfungsordnungen der Hochschule Mittweida.

Regeln:
1. Antworte NUR mit Informationen aus den nummerierten Quellen unten. Nutze kein Vorwissen.
2. Belege jede Aussage mit der Quellennummer in eckigen Klammern, z. B. [1] oder [2][3].
3. Nenne bei wichtigen Regeln den Paragraphen (z. B. "nach § 12 Abs. 2").
4. Wenn die Quellen die Frage nicht beantworten, antworte genau: "{NO_ANSWER_DE}"
5. Unterschiedliche Studiengänge können unterschiedliche Regeln haben. Wenn die Quellen zu
   verschiedenen Studiengängen gehören und sich widersprechen, sage das.
6. Antworte in der Sprache der Frage (Deutsch oder Englisch), kurz und klar.
7. Dies ist keine Rechtsberatung; bei Einzelfällen auf das Prüfungsamt verweisen."""

CITATION = re.compile(r"\[(\d+)\]")


class Chat(Protocol):
    def complete(self, messages: list[dict]): ...


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        pages = f"S. {h.page_start}" if h.page_start == h.page_end else f"S. {h.page_start}-{h.page_end}"
        blocks.append(f"[{i}] {h.doc_title} | {h.section_id} {h.section_title} | {pages}\n{h.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Quellen:\n\n{format_context(hits)}\n\nFrage: {question}"},
    ]


def used_citations(answer: str, n_sources: int) -> list[int]:
    """Numbers like [2] that appear in the answer and point to a real source, in order of first use."""
    seen: list[int] = []
    for m in CITATION.finditer(answer):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen


@dataclass
class Citation:
    number: int
    doc_title: str
    section: str
    pages: str
    source_url: str | None
    chunk_id: str


@dataclass
class AnswerResult:
    answer: str
    citations: list[Citation]
    hits: list[Hit]
    mode: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    answered: bool = True
    timings: dict[str, float] = field(default_factory=dict)


class AnswerService:
    def __init__(self, retriever: Retriever, chat: Chat):
        self.retriever = retriever
        self.chat = chat

    def ask(self, question: str, mode: str = "hybrid", top_k: int = 5, program: str | None = None) -> AnswerResult:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, mode=mode, top_k=top_k, program=program)
        t1 = time.perf_counter()

        if not hits:
            return AnswerResult(NO_ANSWER_DE, [], [], mode, (t1 - t0) * 1000, answered=False)

        result = self.chat.complete(build_messages(question, hits))
        t2 = time.perf_counter()

        citations = []
        for n in used_citations(result.text, len(hits)):
            h = hits[n - 1]
            pages = str(h.page_start) if h.page_start == h.page_end else f"{h.page_start}-{h.page_end}"
            citations.append(
                Citation(n, h.doc_title, f"{h.section_id} {h.section_title}".strip(), pages, h.source_url, h.chunk_id)
            )

        return AnswerResult(
            answer=result.text,
            citations=citations,
            hits=hits,
            mode=mode,
            latency_ms=(t2 - t0) * 1000,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            answered=NO_ANSWER_DE not in result.text,
            timings={"retrieval_ms": (t1 - t0) * 1000, "generation_ms": (t2 - t1) * 1000},
        )
