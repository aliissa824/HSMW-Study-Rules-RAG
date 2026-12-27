"""Retrieve -> build a numbered context -> ask the LLM -> keep only the citations it really used."""

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from app.clarify import ASK_PROGRAM, ASK_START, OLD_RULES, decide, programs_in_question, question_language, start_rule
from app.guard import BLOCKED, is_attack
from app.llm import BlockedByFilter
from app.retrieval.retriever import Hit, Retriever

NO_ANSWER_DE = "Dazu finde ich in den vorliegenden Dokumenten keine Angabe."
NO_ANSWER_EN = "I cannot find this in the available documents."

SYSTEM_PROMPT = f"""Du bist ein Assistent für Studien- und Prüfungsordnungen der Hochschule Mittweida.

Regeln:
1. Antworte NUR mit Informationen aus den nummerierten Quellen unten. Nutze kein Vorwissen.
2. Belege jede Aussage mit der Quellennummer in eckigen Klammern, z. B. [1] oder [2][3].
   In den Klammern steht nur die Nummer, der Paragraph gehört in den Satz.
3. Nenne bei wichtigen Regeln den Paragraphen (z. B. "nach § 12 Abs. 2").
4. Wenn die Quellen die Frage nicht beantworten, antworte genau: "{NO_ANSWER_DE}"
5. Unterschiedliche Studiengänge können unterschiedliche Regeln haben. Wenn die Quellen zu
   verschiedenen Studiengängen gehören und sich widersprechen, sage das.
6. Antworte kurz und klar.
7. Dies ist keine Rechtsberatung; bei Einzelfällen auf das Prüfungsamt verweisen.
8. Ändere nie, wie streng eine Regel ist: Aus "kann" darf nicht "wird" oder "muss" werden.
9. Gilt etwas nur unter einer Bedingung oder nur für eine Gruppe, sage das ausdrücklich, auch was nicht geht."""

LANGUAGE_NOTE = {
    "de": "Antworte auf Deutsch.",
    "en": f'Answer in English. If the sources do not answer the question, reply exactly: "{NO_ANSWER_EN}"',
}

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)(?:[\s,;:][^\]\d][^\]]*)?\]")  # [1], [1, 2] and [1, § 22 Abs. 1]

TOPIC_PROMPT = """Du bekommst eine Frage und Auszüge aus Prüfungsordnungen verschiedener Studiengänge.
Steht in den Auszügen eine Antwort auf die Frage, mindestens für einen Studiengang?
Antworte nur mit JA oder NEIN. Wenn du unsicher bist, antworte JA."""

SHARED_NOTE = """Hinweis: Diese Regel gilt für mehrere Studiengänge (Bachelor, Master, Diplom). Schreibe deshalb
"Abschlussprüfung" statt "Bachelorprüfung" und "Abschlussarbeit" statt "Bachelorarbeit"."""


class Chat(Protocol):
    def complete(self, messages: list[dict]): ...


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        pages = f"S. {h.page_start}" if h.page_start == h.page_end else f"S. {h.page_start}-{h.page_end}"
        blocks.append(f"[{i}] {h.doc_title} | {h.section_id} {h.section_title} | {pages}\n{h.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit], shared: bool = False) -> list[dict]:
    note = f"\n\n{SHARED_NOTE}" if shared else ""
    language = LANGUAGE_NOTE[question_language(question)]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Quellen:\n\n{format_context(hits)}{note}\n\nFrage: {question}\n\n{language}"},
    ]


def used_citations(answer: str, n_sources: int) -> list[int]:
    """Numbers like [2] that appear in the answer and point to a real source, in order of first use."""
    seen: list[int] = []
    for m in CITATION.finditer(answer):
        for n in map(int, m.group(1).split(",")):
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


def to_citation(number: int, h: Hit) -> Citation:
    pages = str(h.page_start) if h.page_start == h.page_end else f"{h.page_start}-{h.page_end}"
    section = f"{h.section_id} {h.section_title}".strip()
    return Citation(number, h.doc_title, section, pages, h.source_url, h.chunk_id)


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
    needs_program: bool = False  # True: this is a question back to the student, not an answer
    options: list[str] = field(default_factory=list)  # programs to show as buttons
    applies_to: list[str] = field(default_factory=list)  # programs this answer is valid for
    needs_start: bool = False  # True: we ask whether the student started before start_cutoff
    start_cutoff: str | None = None  # e.g. "01.09.2025"
    blocked: bool = False  # True: looked like a prompt injection


class AnswerService:
    def __init__(self, retriever: Retriever, chat: Chat, guard: bool = True):
        self.retriever = retriever
        self.chat = chat
        self.guard = guard  # only switched off to measure what the guard adds

    def ask(
        self,
        question: str,
        mode: str = "hybrid_10",
        top_k: int = 5,
        program: str | None = None,
        started_before: bool | None = None,
    ) -> AnswerResult:
        """First the guard, then the real work in _answer()."""
        t0 = time.perf_counter()
        try:
            if self.guard and is_attack(question, self.chat):
                return self._reply(BLOCKED, [], mode, t0, blocked=True)
            return self._answer(question, mode, top_k, program, started_before)
        except BlockedByFilter:
            return self._reply(BLOCKED, [], mode, t0, blocked=True)

    def _answer(
        self,
        question: str,
        mode: str = "hybrid_10",
        top_k: int = 5,
        program: str | None = None,
        started_before: bool | None = None,  # None = we do not know yet
    ) -> AnswerResult:
        t0 = time.perf_counter()
        programs = self.retriever.store.programs()
        options: list[str] = []
        cutoff: str | None = None
        if program is None:
            mentioned = programs_in_question(question, programs)
            if len(mentioned) == 1:  # "... im Master Maschinenbau" already answers our question
                program = mentioned[0]
            elif mentioned:  # "Medieninformatik" could be Bachelor or Master
                return self._ask_back(mentioned, [], mode, t0)

        if program is None and len(programs) > 1:
            hits = self.retriever.search(question, mode=mode, top_k=max(top_k, 20))
            if hits:
                d = decide(question, hits, self.retriever.store, self.retriever.embedder, programs)
                if d.ask and not self._on_topic(question, hits):
                    return self._reply(f"{NO_ANSWER_DE}\n{NO_ANSWER_EN}", hits[:top_k], mode, t0)
                if d.ask:
                    return self._ask_back(d.options, hits[:top_k], mode, t0)
                hits, options, applies_to = d.hits, d.options, d.applies_to
        else:
            hits = self.retriever.search(question, mode=mode, top_k=top_k, program=program)
            applies_to = [program] if program else []
            rule = start_rule(self.retriever.store.transition_chunks(program)) if program and hits else None
            if rule:
                cutoff = f"{rule[0]:%d.%m.%Y}"
                if started_before is not False:  # unknown or before: the current rules may be wrong for them
                    if not self._on_topic(question, hits):
                        return self._reply(f"{NO_ANSWER_DE}\n{NO_ANSWER_EN}", hits, mode, t0)
                    return self._start_date_reply(rule[1], cutoff, started_before, applies_to, mode, t0)
        t1 = time.perf_counter()

        if not hits:
            return AnswerResult(NO_ANSWER_DE, [], [], mode, (t1 - t0) * 1000, answered=False)

        result = self.chat.complete(build_messages(question, hits, shared=len(applies_to) > 1))
        t2 = time.perf_counter()

        return AnswerResult(
            answer=result.text,
            citations=[to_citation(n, hits[n - 1]) for n in used_citations(result.text, len(hits))],
            hits=hits,
            mode=mode,
            latency_ms=(t2 - t0) * 1000,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            answered=not any(no in result.text for no in (NO_ANSWER_DE, NO_ANSWER_EN)),
            timings={"retrieval_ms": (t1 - t0) * 1000, "generation_ms": (t2 - t1) * 1000},
            options=options,
            applies_to=applies_to,
            start_cutoff=cutoff,
        )

    def _on_topic(self, question: str, hits: list[Hit]) -> bool:
        """Small LLM check, so we never ask "Which program?" for something no regulation answers."""
        sections: dict[str, Hit] = {}
        for h in hits:  # one example per §, otherwise 8 copies of the same § fill the list
            sections.setdefault(h.section_id, h)
        context = format_context(list(sections.values())[:5])
        messages = [
            {"role": "system", "content": TOPIC_PROMPT},
            {"role": "user", "content": f"{context}\n\nFrage: {question}"},
        ]
        return not self.chat.complete(messages).text.strip().upper().startswith("NEIN")
        
    @staticmethod
    def _reply(text: str, hits: list[Hit], mode: str, t0: float, **extra) -> AnswerResult:
        """A fixed text instead of an LLM answer: a question back, or "I cannot answer this"."""
        ms = (time.perf_counter() - t0) * 1000
        return AnswerResult(text, [], hits, mode, ms, answered=False, timings={"retrieval_ms": ms}, **extra)

    def _ask_back(self, options: list[str], hits: list[Hit], mode: str, t0: float) -> AnswerResult:
        return self._reply(ASK_PROGRAM, hits, mode, t0, needs_program=True, options=options)

    def _start_date_reply(self, source: Hit, cutoff: str, before: bool | None, applies_to, mode, t0) -> AnswerResult:
        text = OLD_RULES if before else ASK_START
        result = self._reply(
            text.format(date=cutoff, section=source.section_id), [source], mode, t0,
            needs_start=not before, start_cutoff=cutoff, applies_to=applies_to,
        )
        if before:
            result.citations = [to_citation(1, source)]
        return result
