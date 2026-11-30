"""Turn a PDF into clean text, one string per page.

University regulations are digital PDFs (not scans), so PyMuPDF is enough: it is fast and needs no GPU.
The cleaning steps fix the three things that hurt retrieval most in German PDFs:
  1. headers/footers repeated on every page ("Amtliche Bekanntmachungen Nr. 12/2024", "Seite 3 von 20")
  2. words broken across lines ("Prüfungs-\\nleistung" -> "Prüfungsleistung")
  3. messy whitespace
"""

import re
from collections import Counter
from pathlib import Path

HEADING_LINE = re.compile(r"^\s*(§\s*\d|Anlage\s+\d|Anhang\s+\d)")
PAGE_NUMBER_LINE = re.compile(r"^\s*(Seite\s*)?\d{1,3}(\s*(von|/)\s*\d{1,3})?\s*$", re.IGNORECASE)
# a line ending in "Wort-" followed by a line starting in lower case -> hyphenated word
HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-zäöüß])(?!(?:und|oder|bzw)\b)")


def extract_pages(pdf_path: str | Path) -> list[str]:
    """Return the raw text of every page."""
    import pymupdf  # imported here so the rest of the package works without it

    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def _normalize_for_repeat_check(line: str) -> str:
    # "Seite 3 von 20" and "Seite 4 von 20" should count as the same footer
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_lines(pages: list[str], min_share: float = 0.5) -> list[str]:
    """Drop lines that appear on at least `min_share` of the pages (headers and footers)."""
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        # only lines with some length: short ones like "(1)" are paragraph numbers, not footers
        counts.update(
            {
                _normalize_for_repeat_check(line)
                for line in page.splitlines()
                if len(line.strip()) >= 6 and not HEADING_LINE.match(line)  # headings repeat in the TOC
            }
        )
    threshold = max(3, int(len(pages) * min_share))
    repeated = {line for line, n in counts.items() if n >= threshold}

    cleaned = []
    for page in pages:
        kept = [line for line in page.splitlines() if _normalize_for_repeat_check(line) not in repeated]
        cleaned.append("\n".join(kept))
    return cleaned


def clean_page(text: str) -> str:
    text = text.replace("­", "")  # soft hyphens
    text = text.replace(" ", " ")
    lines = [line.rstrip() for line in text.splitlines()]
    lines = [line for line in lines if not PAGE_NUMBER_LINE.match(line)]
    text = "\n".join(lines)
    text = HYPHEN_BREAK.sub(r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(pdf_path: str | Path) -> list[str]:
    """Extract and clean all pages. Index i in the result is page i + 1."""
    pages = extract_pages(pdf_path)
    pages = remove_repeated_lines(pages)
    return [clean_page(p) for p in pages]
