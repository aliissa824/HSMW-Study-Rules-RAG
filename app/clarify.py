"""Decide with plain code (no LLM) whether we must ask the student for their program.

The regulations are almost copies of each other, so the same § often says the same thing everywhere,
but sometimes one number is different. Steps when no program was chosen:

  1. take the best § from the search and load the same § of every program
  2. find the paragraph "(1)", "(2)", ... that fits the question best
  3. compare that paragraph across programs
       same everywhere -> answer now, using only the paragraphs that are the same everywhere
       different       -> ask "Which program?" and offer buttons

If we are not sure that two texts mean the same, they count as different. Asking once too often is
cheap, a wrong rule is not.
"""

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date
from difflib import SequenceMatcher

from app.retrieval.retriever import Hit, to_hit

ASK_PROGRAM = (
    "Diese Regel ist nicht in allen Studiengängen gleich. In welchem Studiengang bist du?\n"
    "This rule is not the same in every program. Which program are you in?"
)

ASK_START = (
    "Hast du dein Studium vor dem {date} begonnen? Dann gelten für dich andere Regeln.\n"
    "Did you start your studies before {date}? Then different rules apply to you."
)
OLD_RULES = (
    "Du hast dein Studium vor dem {date} begonnen. Für dich gelten andere Regeln oder eine ältere Ordnung, "
    "die ich nicht habe. Deshalb gebe ich dir hier keine Antwort. Details stehen in {section} [1], "
    "bei Fragen hilft das Prüfungsamt.\n"
    "You started before {date}, so other or older regulations apply. I do not have them. See {section} [1]."
)

PARAGRAPH_NUMBER = re.compile(r"(?<!\d\s)(?<!\d)\(\s*(\d+)[a-z]?\s*\)\s")  # "(2) ", but not "§ 20 (2) "
DEGREE = re.compile(r"^(bachelor|master|diplom)")
WORD = re.compile(r"\w+")
GERMAN, ENGLISH = {"der", "die", "und", "ist", "nicht"}, {"the", "of", "and", "is", "not"}
# if one of these words was changed, the rule changed, even when the spelling is close
CRITICAL = re.compile(r"\d|^(nicht|kein\w*|ohne|nur|muss|müssen|kann|können|soll\w*|darf|dürfen)$")


@dataclass
class Decision:
    ask: bool
    options: list[str] = field(default_factory=list)  # programs to offer as buttons
    applies_to: list[str] = field(default_factory=list)  # programs that share this rule
    hits: list[Hit] = field(default_factory=list)  # sources, reduced to the shared paragraphs


def language(text: str) -> str:
    words = Counter(WORD.findall(text.lower()))
    return "en" if sum(words[w] for w in ENGLISH) > sum(words[w] for w in GERMAN) else "de"

ENGLISH_QUESTION = set("the of and is are how what when which who can do does i my to a for if get much many".split())
GERMAN_QUESTION = set("der die das und ist wie was wann wer kann ich mein meine zu ein eine für wenn darf muss".split())


def question_language(question: str) -> str:
    """Questions are short, so they need their own word lists. German if we cannot tell."""
    words = WORD.findall(question.lower())
    english, german = (sum(w in known for w in words) for known in (ENGLISH_QUESTION, GERMAN_QUESTION))
    return "en" if english > german else "de"

def split_paragraphs(body: str) -> list[str]:
    """Cut "(1) ... (2) ..." into paragraphs. Only numbers that count up are real paragraph starts."""
    cuts, expected = [], None
    for m in PARAGRAPH_NUMBER.finditer(body):
        n = int(m.group(1))
        if expected is None or n == expected:
            cuts.append(m.start())
            expected = n + 1
    if not cuts:
        return [body.strip()]
    if body[: cuts[0]].strip():
        cuts.insert(0, 0)
    return [body[a:b].strip() for a, b in zip(cuts, cuts[1:] + [len(body)], strict=True)]


def _words(text: str, ignore: set[str]) -> list[str]:
    """Lowercase words. Program names are dropped, "Bachelorarbeit" and "Diplomarbeit" become "xarbeit"."""
    return [DEGREE.sub("x", w) for w in WORD.findall(text.lower()) if w not in ignore]


def _harmless(a: str, b: str) -> bool:
    """True for spelling variants ("bewertender" / "bewertende"), False if the meaning may change."""
    if CRITICAL.search(a) or CRITICAL.search(b) or a == "un" + b or b == "un" + a:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.8


def same_rule(a: str, b: str, ignore: set[str]) -> bool:
    wa, wb = _words(a, ignore), _words(b, ignore)
    for op, a1, a2, b1, b2 in SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if a2 - a1 != b2 - b1:  # words were added or removed
            return False
        if not all(_harmless(x, y) for x, y in zip(wa[a1:a2], wb[b1:b2], strict=True)):
            return False
    return True


def programs_in_question(question: str, programs: list[str]) -> list[str]:
    """"Wie lange dauert Maschinenbau im Master?" -> ["Maschinenbau (M.Eng.)"]"""
    q = question.lower()
    names = {p: p.split(" (")[0].lower() for p in programs}
    mentioned = {n for n in names.values() if n in q}
    if not mentioned:
        return []
    longest = max(mentioned, key=len)
    found = [p for p, n in names.items() if n.startswith(longest)]
    for word, mark in (("bachelor", "(b"), ("master", "(m"), ("diplom", "(diplom")):
        narrowed = [p for p in found if mark in p.lower()]
        if word in q and narrowed:
            return narrowed
    return found


def _best_paragraph(question: str, title: str, paragraphs: list[str], embedder) -> str:
    if len(paragraphs) == 1:
        return paragraphs[0]
    q, *vectors = embedder.embed_texts([question] + [f"{title}\n{p}" for p in paragraphs])
    scores = [sum(x * y for x, y in zip(q, v, strict=True)) for v in vectors]
    return paragraphs[scores.index(max(scores))]


def _body(chunk: dict) -> str:
    return chunk["text"].split("\n", 1)[-1]  # the first line is our own header


def decide(question: str, hits: list[Hit], store, embedder, programs: list[str]) -> Decision:
    # Texts can only be compared inside one language, so start from the one most programs use
    main_language = Counter(language(h.text) for h in {h.doc_id: h for h in hits}.values()).most_common(1)[0][0]
    top = next(h for h in hits if language(h.text) == main_language)

    by_program: dict[str, list[dict]] = {p: [] for p in programs}
    for chunk in store.section_chunks(top.section_id):
        if chunk.get("program") in by_program:
            by_program[chunk["program"]].append(chunk)

    reference = next((p for p, cs in by_program.items() if any(c["doc_id"] == top.doc_id for c in cs)), None)
    if reference is None:
        return Decision(ask=True, options=programs)

    other_language = [p for p, cs in by_program.items() if cs and language(cs[0]["text"]) != main_language]
    compare = [p for p in programs if p not in other_language and p != reference]
    ignore = {w for p in programs for w in WORD.findall(p.lower())}
    paragraphs = {p: [x for c in cs for x in split_paragraphs(_body(c))] for p, cs in by_program.items()}

    def shared(paragraph: str) -> bool:
        return all(any(same_rule(paragraph, x, ignore) for x in paragraphs[p]) for p in compare)

    best = _best_paragraph(question, top.section_title, paragraphs[reference], embedder)
    if not compare or not shared(best):
        return Decision(ask=True, options=programs)

    # The LLM only gets paragraphs that are the same everywhere, so it cannot quote a special rule
    ranks = {h.chunk_id: h.ranks for h in hits}
    reduced = []
    for chunk in by_program[reference]:
        text = "\n".join(p for p in split_paragraphs(_body(chunk)) if shared(p))
        if text:
            reduced.append(replace(to_hit(chunk), text=text, ranks=ranks.get(chunk["chunk_id"], {})))
    return Decision(ask=False, options=other_language, applies_to=[reference, *compare], hits=reduced)


# --- start date: older students often have to follow an older regulation ---------------------------

_MONTHS = ["januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober",
           "november", "dezember"]
_MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
              "november", "december"]
MONTH = {name: i % 12 + 1 for i, name in enumerate(_MONTHS + _MONTHS_EN)}
# "vor dem 01 .09 .2025", "nach dem 1. September 2018", "before 1 September 2020"
START_DATE = re.compile(
    r"\b(?:(?:vor|nach|ab|seit)\s+dem|before|after|from|since)\s+(\d{1,2})\s*\.?\s*(\d{1,2}|[a-zä]+)\s*\.?\s*(\d{4})",
    re.IGNORECASE,
)


def start_rule(chunks: list[dict]) -> tuple[date, Hit] | None:
    """The newest start date named in "Übergangsbestimmungen", and the text that says so."""
    found = []
    for chunk in chunks:
        for day, month, year in START_DATE.findall(_body(chunk)):
            number = int(month) if month.isdigit() else MONTH.get(month.lower(), 0)
            try:
                found.append((date(int(year), number, int(day)), chunk))
            except ValueError:  # not a real date
                continue
    if not found:
        return None
    day, chunk = max(found, key=lambda x: x[0])
    return day, to_hit(chunk)
