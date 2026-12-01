"""Turn a PDF into clean text, one string per page.

University regulations are digital PDFs (not scans), so PyMuPDF is enough: it is fast and needs no GPU.
The cleaning steps fix the three things that hurt retrieval most in German PDFs:
  1. headers/footers repeated on every page ("Amtliche Bekanntmachungen Nr. 12/2024", "Seite 3 von 20")
  2. words broken across lines ("Prüfungs-\\nleistung" -> "Prüfungsleistung")
  3. messy whitespace
"""

import logging
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

HEADING_LINE = re.compile(r"^\s*(§\s*\d|Anlage\s+\d|Anhang\s+\d)")
# "3. Abschnitt: Modulprüfungen" groups several § together; it is not content of the § before it
CHAPTER_LINE = re.compile(r"^\s*(?:\d+\.\s*Abschnitt\b|Section\s+\d+:)")
PAGE_NUMBER_LINE = re.compile(r"^\s*(Seite\s*)?\d{1,3}(\s*(von|/)\s*\d{1,3})?\s*$", re.IGNORECASE)
# a line ending in "Wort-" followed by a line starting in lower case -> hyphenated word
HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-zäöüß])(?!(?:und|oder|bzw)\b)")


def _is_section_image(bbox, page_width: float) -> str | None:
    """Many HSMW PDFs draw "§ 12" as a tiny picture (Word auto-numbering exported as an image).
    Returns "toc" for one at the left margin (table of contents), "body" for one centered above
    a heading, None for any other picture."""
    x0, y0, x1, y1 = bbox
    width, height = x1 - x0, y1 - y0
    if not (6 <= height <= 12 and 6 <= width <= 30):
        return None
    if x0 < 100:
        return "toc"
    if abs((x0 + x1) / 2 - page_width / 2) < 30:
        return "body"
    return None


def extract_pages(pdf_path: str | Path) -> list[str]:
    """Return the text of every page, rebuilt line by line from the page layout.

    Two things are done here that plain page.get_text() does not do:
      * pieces of text on the same visual line are joined ("(1)" + "Diese Ordnung ..." -> one line)
      * "§ n" pictures are turned back into text. They are numbered by counting: the n-th picture
        in the table of contents is § n, and so is the n-th picture in the body.
    """
    import pymupdf  # imported here so the rest of the package works without it

    counters = {"toc": 0, "body": 0}
    pages: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            items = []  # (y_center, x0, text)
            for block in page.get_text("dict")["blocks"]:
                if block["type"] == 1:  # picture
                    kind = _is_section_image(block["bbox"], page.rect.width)
                    if kind:
                        counters[kind] += 1
                        y_center = (block["bbox"][1] + block["bbox"][3]) / 2
                        items.append((y_center, block["bbox"][0], f"§ {counters[kind]}"))
                    continue
                for line in block["lines"]:
                    text = "".join(span["text"] for span in line["spans"])
                    if text.strip():
                        y_center = (line["bbox"][1] + line["bbox"][3]) / 2
                        items.append((y_center, line["bbox"][0], text.strip()))

            # group items into visual rows (centers less than 4 points apart), left to right
            items.sort(key=lambda it: (it[0], it[1]))
            rows: list[list[tuple]] = []
            for it in items:
                if rows and abs(it[0] - rows[-1][0][0]) < 4:
                    rows[-1].append(it)
                else:
                    rows.append([it])
            pages.append("\n".join(" ".join(t for _, _, t in sorted(row, key=lambda i: i[1])) for row in rows))

    if counters["toc"] and counters["body"] and counters["toc"] != counters["body"]:
        logger.warning(
            "%s: %d § pictures in the table of contents but %d in the body – check the § numbers",
            Path(pdf_path).name, counters["toc"], counters["body"],
        )
    return pages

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
    lines = [line for line in lines if not PAGE_NUMBER_LINE.match(line) and not CHAPTER_LINE.match(line)]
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
