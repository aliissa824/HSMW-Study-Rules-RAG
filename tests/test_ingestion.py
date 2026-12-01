from pathlib import Path

from app.db import Chunk, Document
from app.ingestion.chunker import chunk_document, find_sections, join_pages, page_of
from app.ingestion.pdf_parser import clean_page, parse_pdf, remove_repeated_lines
from app.ingestion.pipeline import IngestionPipeline, slugify
from app.retrieval.index_config import build_index_body
from tests.fakes import FakeEmbedder, FakeStore
from tests.fixtures import write_fake_pdf


def test_clean_page_joins_hyphenated_words_and_drops_page_numbers():
    text = "Die Prüfungs-\nleistung wird bewertet.\nSeite 3 von 10\nBachelor- und Masterstudium"
    cleaned = clean_page(text)
    assert "Prüfungsleistung" in cleaned
    assert "Seite 3" not in cleaned
    assert "Bachelor- und" in cleaned  # "-\nund" style lists must not be glued


def test_repeated_header_removed_but_headings_kept():
    pages = [f"Amtliche Bekanntmachung Nr. 7\n§ {i} Titel\nText {i}" for i in range(1, 5)]
    pages[0] += "\n§ 2 Titel"  # same heading twice (table of contents)
    cleaned = remove_repeated_lines(pages)
    assert all("Amtliche Bekanntmachung" not in p for p in cleaned)
    assert "§ 2 Titel" in cleaned[1]


def test_page_of_uses_offsets():
    full, offsets = join_pages(["aaa", "bbb", "ccc"])
    assert page_of(0, offsets) == 1
    assert page_of(full.index("bbb"), offsets) == 2
    assert page_of(len(full) - 1, offsets) == 3


def test_sections_skip_toc_and_references(tmp_path: Path):
    pages = parse_pdf(write_fake_pdf(tmp_path / "po.pdf"))
    full, _ = join_pages(pages)
    sections = find_sections(full)
    ids = [s.section_id for s in sections]
    assert ids == ["Präambel", "§ 1", "§ 2", "§ 3", "§ 4", "Anlage 1"]
    titles = {s.section_id: s.title for s in sections}
    assert titles["§ 3"] == "Prüfungsausschuss"  # title on the line after "§ 3"
    assert titles["§ 4"] == "Wiederholung von Prüfungsleistungen"  # not "Abs. 2 gilt ..."


def test_chunks_have_header_pages_and_size_limit(tmp_path: Path):
    pages = parse_pdf(write_fake_pdf(tmp_path / "po.pdf"))
    chunks = chunk_document(pages, "PO Mathe", max_words=40, overlap_words=10)
    assert all(c.word_count <= 40 for c in chunks)
    s3 = [c for c in chunks if c.section_id == "§ 3"]
    assert s3[0].text.startswith("PO Mathe – § 3 Prüfungsausschuss\n")
    assert (s3[0].page_start, s3[-1].page_end) == (2, 3)  # § 3 runs over a page break
    s4 = next(c for c in chunks if c.section_id == "§ 4")
    assert "zweimal wiederholt" in s4.body


def test_combined_document_gets_part_prefixes():
    """HSMW often publishes Studienordnung + Prüfungsordnung in one PDF, both starting at § 1."""
    so = "Studienordnung für den Bachelorstudiengang Informatik\n§ 1 Geltungsbereich\n" + "Text der SO. " * 20
    so += "\n§ 2 Studienbeginn\n" + "Beginn im Wintersemester. " * 10
    po = "\nPrüfungsordnung für den Bachelorstudiengang Informatik\n§ 1 Geltungsbereich\n" + "Text der PO. " * 20
    po += "\n§ 2 Prüfungsfristen\n" + "Fristen. " * 10
    full, _ = join_pages([so, po])
    ids = [s.section_id for s in find_sections(full)]
    assert ids == ["SO § 1", "SO § 2", "PO § 1", "PO § 2"]


def test_pipe_separator_and_spaced_paragraph_numbers():
    page = "§ 1 | Geltungsbereich\n( 1 ) Erster Absatz mit Text.\n( 2 ) Zweiter Absatz mit Text."
    full, _ = join_pages([page])
    (section,) = find_sections(full)
    assert section.title == "Geltungsbereich"
    chunks = chunk_document([page], "Doc", max_words=8, overlap_words=1)
    assert [c.body.split()[0] for c in chunks] == ["(", "("]  # split at each "( n )"


def test_long_paragraph_is_split_with_overlap():
    pages = ["§ 1 Allgemeines\n" + " ".join(f"wort{i}" for i in range(250))]
    chunks = chunk_document(pages, "Doc", max_words=100, overlap_words=20)
    assert len(chunks) == 3
    assert chunks[1].body.split()[0] == "wort80"


def test_slugify_handles_umlauts():
    assert slugify("Prüfungsordnung_Maßnahmen 2024") == "prufungsordnung-massnahmen-2024"


def test_index_body_has_german_and_vector_fields():
    body = build_index_body(1536)
    text = body["mappings"]["properties"]["text"]
    assert text["analyzer"] == "german_custom"
    assert set(text["fields"]) == {"std", "ngram"}
    assert body["mappings"]["properties"]["embedding"]["dimension"] == 1536


def test_pipeline_writes_db_and_index_and_is_idempotent(session_factory, pdf_folder):
    store, embedder = FakeStore(), FakeEmbedder()
    pipe = IngestionPipeline(session_factory, store, embedder, max_words=60, overlap_words=10)

    first = pipe.ingest_folder(pdf_folder)
    assert first.added == ["PO_BA_Angewandte_Mathematik.pdf"] and not first.failed
    with session_factory() as s:
        doc = s.get(Document, "po-ba-angewandte-mathematik")
        assert doc.program == "Angewandte Mathematik (B.Sc.)"
        assert doc.num_chunks == s.query(Chunk).count() == store.count() > 0

    second = pipe.ingest_folder(pdf_folder)
    assert second.skipped == ["PO_BA_Angewandte_Mathematik.pdf"]

    forced = pipe.ingest_folder(pdf_folder, force=True)
    assert forced.updated == ["PO_BA_Angewandte_Mathematik.pdf"]
    with session_factory() as s:
        assert s.query(Chunk).count() == store.count()  # old chunks replaced, not duplicated



def test_section_numbers_drawn_as_pictures_are_restored(tmp_path: Path):
    """Many HSMW PDFs draw "§ n" as a tiny image. Build such a PDF and check § numbers come back."""
    import pymupdf

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 12, 8), False)
    pix.clear_with(0)
    doc = pymupdf.open()
    toc = doc.new_page()  # table of contents: picture at the left margin + title on the same line
    for i, title in enumerate(["Geltungsbereich", "Regelstudienzeit"]):
        y = 100 + i * 14
        toc.insert_image(pymupdf.Rect(71, y, 83, y + 8), pixmap=pix)
        toc.insert_text((86, y + 7), title, fontsize=10)
    body = doc.new_page()  # body: picture centered above the title
    body_sections = [("Geltungsbereich", "Diese Ordnung gilt."), ("Regelstudienzeit", "Sieben Semester.")]
    for i, (title, text) in enumerate(body_sections):
        y = 100 + i * 80
        x = body.rect.width / 2 - 6
        body.insert_image(pymupdf.Rect(x, y, x + 12, y + 8), pixmap=pix)
        body.insert_text((250, y + 22), title, fontsize=10)
        body.insert_text((71, y + 45), "(1) " + text, fontsize=10)
    doc.save(tmp_path / "pics.pdf")

    pages = parse_pdf(tmp_path / "pics.pdf")
    full, _ = join_pages(pages)
    sections = [(s.section_id, s.title) for s in find_sections(full)]
    assert sections == [("§ 1", "Geltungsbereich"), ("§ 2", "Regelstudienzeit")]


def test_ocr_mistakes_and_two_line_titles():
    body = "(1) " + "Ein ganz normaler Satz aus der Ordnung mit genug Wörtern. " * 3 + "\n"
    page = (
        "§ 1 Geltungsbereich\n" + body + "§ 2 Zugang\n" + body + "§ 3 Aufbau\n" + body
        + "§ 4 Studienablaufplan\n" + body
        + "§S\nPrüfungsaufbau\n" + body  # OCR read "5" as "S"
        + "§ 6 Anrechnung von Studienzeiten, Studienleistungen,\nPrüfungsleistungen und Leistungspunkten\n" + body
        + "Studienablaufplan\nModul Semester Credits Analysis Algebra Statistik"
    )
    full, _ = join_pages([page])
    sections = {s.section_id: s.title for s in find_sections(full)}
    assert sections["§ 5"] == "Prüfungsaufbau"
    assert sections["§ 6"] == "Anrechnung von Studienzeiten, Studienleistungen, Prüfungsleistungen und Leistungspunkten"
    assert "Anlage Studienablaufplan" in sections



def test_lowercase_title_only_for_next_number_and_english_references_rejected():
    body = "(1) " + "A normal sentence from the regulation with enough words in it. " * 3 + "\n"
    page = (
        "§ 1 Scope\n" + body + "§ 2 Admission\n" + body + "§ 3 Structure\n" + body
        + "§ 4\nstudy plan and module catalogue\n" + body  # lowercase in the original document
        + "§ 20 (2) sentence 2 applies accordingly.\n"  # a reference, not a heading
        + "§ 5 Examination structure\n" + body
    )
    full, _ = join_pages([page])
    sections = {s.section_id: s.title for s in find_sections(full)}
    assert sections["§ 4"] == "study plan and module catalogue"
    assert "§ 20" not in sections and sections["§ 5"] == "Examination structure"