"""Structure-aware chunking for German regulations.

Most RAG tutorials cut text every N words. Regulations already have a structure that people use when
they ask questions ("§ 12 Wiederholung von Prüfungen"), so we cut along it:

  document -> sections (§ 1, § 2, ..., Anlage 1)  -> paragraphs "(1)", "(2)"  -> chunks of <= max_words

Every chunk starts with a short header (document title + § + section title). That header helps both
BM25 and embeddings, and lets us cite "§ 12, S. 7" in the answer.

Things this handles:
  * Table of contents: every § appears there once, then again in the body. We keep the longer copy.
  * References in running text: a wrapped line can start with "§ 12 Abs. 3 gilt ...". We only accept
    a § line as a heading if its title looks like a title and its number fits the running sequence.
  * Page numbers: we track character offsets, so each chunk knows its first and last page.
"""

import bisect
import re
from dataclasses import dataclass

# the number may contain OCR mistakes from scanned PDFs: "§S" is really "§5"
SECTION_LINE = re.compile(r"^§\s*([0-9SOIl]{1,3})\s*([a-z]?)\b[ \t]*(.*)$")
OCR_DIGITS = str.maketrans({"S": "5", "O": "0", "I": "1", "l": "1"})
TITLE_CONTINUES = (",", "-", " und", " sowie", " oder")  # a title ending like this goes on in the next line
APPENDIX_LINE = re.compile(r"^(Anlage|Anhang)\s+(\d+[a-z]?)\b[ \t:.\-–]*(.*)$")
# the study plan table often starts with just "Studienablaufplan" (or "Anlage Studienablaufplan"), no number
STUDY_PLAN_LINE = re.compile(r"^(?:Anlage\s+|Appendix:?\s*)?(?:Studienablaufplan|Study plan)$", re.IGNORECASE)
PARAGRAPH_START = re.compile(r"^\(\s*\d+[a-z]?\s*\)\s", re.MULTILINE)  # "(1) " and "( 1 ) "
NOT_A_TITLE_START = re.compile(
    r"^(?:Abs\.|Absatz|Satz|Nr\.|S\.|bis|und|oder|gilt|gelten|ist|sind|in|der|die|das|bleibt"
    r"|sentence|para\.|paragraph|applies|apply|shall|of|and|or|to|the|is|are)(?!\w)",
    re.IGNORECASE,
)
EMPTY_SECTION_TITLE = re.compile(r"^\((?:nicht belegt|weggefallen|aufgehoben|not used|repealed)\)$", re.IGNORECASE)
TITLE_SEPARATORS = "|:–-. \t"  # "§ 1 | Geltungsbereich", "§ 1: Geltungsbereich"
PART_NAMES = [  # combined PDFs restart at § 1 for each part; checked in this order
    ("Studien- und Prüfungsordnung", "SPO"),
    ("Prüfungsordnung", "PO"),
    ("Studienordnung", "SO"),
]
TOC_MAX_MEAN_WORDS = 12  # a "part" whose sections average fewer words is a table of contents


@dataclass
class Section:
    section_id: str  # "§ 12", "Anlage 2", "Präambel"; "PO § 12" in combined documents
    title: str
    start: int  # character offsets of the body in the full text
    end: int
    part: int = 0  # increases each time numbering restarts at § 1


@dataclass
class ChunkData:
    chunk_index: int
    section_id: str
    section_title: str
    page_start: int
    page_end: int
    text: str  # header + body, this is what gets embedded and indexed
    body: str
    word_count: int


def join_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Concatenate pages and remember where each page starts."""
    offsets, parts, pos = [], [], 0
    for page in pages:
        offsets.append(pos)
        parts.append(page)
        pos += len(page) + 2  # the "\n\n" separator
    return "\n\n".join(parts), offsets


def page_of(offset: int, page_offsets: list[int]) -> int:
    """1-based page number for a character offset."""
    return bisect.bisect_right(page_offsets, offset)


def _clean_title(title: str) -> str:
    return title.strip().lstrip(TITLE_SEPARATORS).strip()


def _looks_like_title(title: str, allow_lowercase: bool = False) -> bool:
    title = _clean_title(title)
    if EMPTY_SECTION_TITLE.match(title):
        return True  # "(nicht belegt)": a real heading of an unused §
    if not title or len(title) > 150 or len(title.split()) > 14:
        return False
    if title.startswith("(") or NOT_A_TITLE_START.match(title):
        return False  # "§ 20 (2) sentence 2 applies", "§ 4 Abs. 2 gilt" are references
    if title[0].islower() and not allow_lowercase:
        return False
    return not title.endswith((",", ";"))

def _fits_sequence(num: int, suffix: str, prev_num: int, prev_suffix: str) -> bool:
    """§ numbers in a regulation run 1, 2, 3, 3a, 4, ... A reference to '§ 27' in the middle of § 5 does not."""
    if num == 1 and not suffix:
        return True  # first section, or numbering starting again (after a TOC, or a new part)
    if num == prev_num:
        return suffix > prev_suffix  # 12 -> 12a
    return prev_num < num <= prev_num + 2


def _find_headings(full_text: str) -> list[tuple[str, str, int, int, int]]:
    """(section_id, title, heading_start, body_start, part) for every accepted heading."""
    lines = full_text.split("\n")
    headings: list[tuple[str, str, int, int, int]] = []
    prev_num, prev_suffix, part = 0, "", 0
    pos = 0

    for i, line in enumerate(lines):
        line_start = pos
        pos += len(line) + 1
        stripped = line.strip()

        m = SECTION_LINE.match(stripped)
        if m and m.group(1).translate(OCR_DIGITS).isdigit():
            num, suffix = int(m.group(1).translate(OCR_DIGITS)), m.group(2)
            title, used = _clean_title(m.group(3)), 0
            if not title and i + 1 < len(lines):  # "§ 12" on one line, title on the next
                used = 1
                title = _clean_title(lines[i + 1])
            # titles over two lines: "Anrechnung von Studienzeiten, Studienleistungen," + "Prüfungsleistungen ..."
            while title.endswith(TITLE_CONTINUES) and i + used + 1 < len(lines) and used < 3:
                used += 1
                joiner = "" if title.endswith("-") else " "
                title = f"{title}{joiner}{lines[i + used].strip()}"
            # a lowercase title ("study plan and module catalogue") is only trusted for exactly the next number
            is_next = num == prev_num + 1 and not suffix
            if _looks_like_title(title, allow_lowercase=is_next) and _fits_sequence(num, suffix, prev_num, prev_suffix):
                if num == 1 and not suffix and headings:
                    part += 1
                body_start = pos + sum(len(lines[i + k]) + 1 for k in range(1, used + 1))
                headings.append((f"§ {num}{suffix}", title, line_start, body_start, part))
                prev_num, prev_suffix = num, suffix
            continue

        if STUDY_PLAN_LINE.match(stripped):
            headings.append(("Anlage Studienablaufplan", "Studienablaufplan", line_start, pos, part))
            continue

        m = APPENDIX_LINE.match(stripped)
        if m and len(stripped) < 160 and (not _clean_title(m.group(3)) or _looks_like_title(m.group(3))):
            title = _clean_title(m.group(3)) or f"{m.group(1)} {m.group(2)}"
            headings.append((f"{m.group(1)} {m.group(2)}", title, line_start, pos, part))
    return headings


def _part_label(full_text: str, part_start: int, number: int) -> str:
    """Name a part by the closest 'Prüfungsordnung' / 'Studienordnung' mention before its § 1."""
    window = full_text[max(0, part_start - 800) : part_start]
    best_pos, best_label = -1, f"Teil {number}"
    for name, label in PART_NAMES:
        found = window.rfind(name)
        if found > best_pos:
            best_pos, best_label = found, label
    return best_label


def find_sections(full_text: str) -> list[Section]:
    headings = _find_headings(full_text)

    sections: list[Section] = []
    first_heading = headings[0][2] if headings else len(full_text)
    if len(full_text[:first_heading].split()) >= 30:
        sections.append(Section("Präambel", "Präambel / Allgemeines", 0, first_heading, part=-1))
    for j, (sid, title, _, body_start, part) in enumerate(headings):
        end = headings[j + 1][2] if j + 1 < len(headings) else len(full_text)
        sections.append(Section(sid, title, body_start, end, part))

    def words(s: Section) -> int:
        return len(full_text[s.start : s.end].split())

    # 1. drop parts that are really a table of contents (many sections, almost no text)
    by_part: dict[int, list[Section]] = {}
    for s in sections:
        by_part.setdefault(s.part, []).append(s)
    toc_parts = {
        p for p, secs in by_part.items()
        if p >= 0 and len(secs) >= 3 and sum(map(words, secs)) / len(secs) < TOC_MAX_MEAN_WORDS
    }
    sections = [s for s in sections if s.part not in toc_parts]

    # 2. same id twice inside one part (e.g. TOC without restart): keep the longer copy
    best: dict[tuple[int, str], Section] = {}
    for s in sections:
        key = (s.part, s.section_id)
        if key not in best or words(s) > words(best[key]):
            best[key] = s
    sections = [s for s in sections if best[(s.part, s.section_id)] is s and words(s) > 0]

    # 3. several real parts (Studienordnung + Prüfungsordnung in one PDF): make ids unique
    real_parts = sorted({s.part for s in sections if s.part >= 0})
    if len(real_parts) > 1:
        labels: dict[int, str] = {}
        for n, p in enumerate(real_parts, start=1):
            first = next(h for h in headings if h[4] == p)
            label = _part_label(full_text, first[2], n)
            labels[p] = label if label not in labels.values() else f"{label} {n}"
        for s in sections:
            if s.part >= 0:
                s.section_id = f"{labels[s.part]} {s.section_id}"
    return sections


def _paragraph_spans(full_text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a section body at "(1)", "(2)", ... or, if there are none, at blank lines."""
    body = full_text[start:end]
    cuts = [m.start() for m in PARAGRAPH_START.finditer(body)]
    if not cuts:
        cuts = [0] + [m.end() for m in re.finditer(r"\n\s*\n", body)]
    if not cuts or cuts[0] != 0:
        cuts = [0] + cuts
    spans = []
    for a, b in zip(cuts, cuts[1:] + [len(body)], strict=False):
        if body[a:b].strip():
            spans.append((start + a, start + b))
    return spans


def _word_windows(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max(1, max_words - overlap)
    out = []
    for i in range(0, len(words), step):
        out.append(" ".join(words[i : i + max_words]))
        if i + max_words >= len(words):
            break
    return out


def chunk_document(
    pages: list[str],
    doc_title: str,
    max_words: int = 300,
    overlap_words: int = 50,
) -> list[ChunkData]:
    full_text, page_offsets = join_pages(pages)
    chunks: list[ChunkData] = []

    for section in find_sections(full_text):
        if section.section_id == "Präambel":
            header = f"{doc_title} – {section.title}"
        elif section.section_id.endswith(section.title):
            header = f"{doc_title} – {section.section_id}"  # appendix without its own title
        else:
            header = f"{doc_title} – {section.section_id} {section.title}"

        # pack whole paragraphs together until max_words is reached
        groups: list[list[tuple[int, int]]] = [[]]
        words_in_group = 0
        for span in _paragraph_spans(full_text, section.start, section.end):
            n = len(full_text[span[0] : span[1]].split())
            if groups[-1] and words_in_group + n > max_words:
                groups.append([])
                words_in_group = 0
            groups[-1].append(span)
            words_in_group += n

        for group in groups:
            if not group:
                continue
            g_start, g_end = group[0][0], group[-1][1]
            raw = " ".join(full_text[g_start:g_end].split())
            # a single huge paragraph (tables, long lists) still needs to be cut
            for body in _word_windows(raw, max_words, overlap_words):
                chunks.append(
                    ChunkData(
                        chunk_index=len(chunks),
                        section_id=section.section_id,
                        section_title=section.title,
                        page_start=page_of(g_start, page_offsets),
                        page_end=page_of(max(g_start, g_end - 1), page_offsets),
                        text=f"{header}\n{body}",
                        body=body,
                        word_count=len(body.split()),
                    )
                )
    return chunks
