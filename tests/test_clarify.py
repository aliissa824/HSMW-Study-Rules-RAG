from app.answer import NO_ANSWER_DE, AnswerService, used_citations
from app.clarify import programs_in_question, same_rule, split_paragraphs
from app.retrieval.retriever import Retriever
from tests.fakes import FakeChat, FakeEmbedder, FakeStore

MB, BW = "Maschinenbau (Diplom)", "Betriebswirtschaft (B.A.)"
IGNORE = {"maschinenbau", "diplom", "betriebswirtschaft", "b", "a"}
RETAKE = "Die nicht bestandene Prüfung und die Klausur kann einmal wiederholt werden."


def _service():
    store, embedder = FakeStore(), FakeEmbedder()
    for program, weeks in ((MB, 24), (BW, 12)):
        for i, (section, title, text) in enumerate(
            [
                ("§ 22", "Wiederholung", RETAKE),
                ("§ 32", "Abschlussarbeit", f"Die Bearbeitungszeit der Arbeit beträgt {weeks} Wochen und ist fest."),
            ]
        ):
            doc = program[:2].lower()
            store.index_chunks([{
                "chunk_id": f"{doc}:{i}", "doc_id": doc, "doc_title": program, "program": program,
                "section_id": section, "section_title": title, "chunk_index": i, "page_start": 1, "page_end": 1,
                "text": f"{program} – {section} {title}\n{text}", "embedding": embedder.embed_query(text),
            }])
    chat = FakeChat()
    return AnswerService(Retriever(store, embedder), chat), chat


def test_same_rule_ignores_spelling_but_not_meaning():
    assert same_rule("Die Diplomarbeit ist fristgemäß", "Die Bachelorarbeit ist fristgemäß", IGNORE)
    assert same_rule("ein zu bewertender Beitrag", "ein zu bewertende Beitrag", IGNORE)
    assert not same_rule("beträgt 12 Wochen", "beträgt 24 Wochen", IGNORE)
    assert not same_rule("beträgt sechs Semester", "beträgt zwei Semester", IGNORE)
    assert not same_rule("das ist zulässig", "das ist unzulässig", IGNORE)
    assert not same_rule("das ist zulässig", "das ist nicht zulässig", IGNORE)


def test_paragraph_split_ignores_references():
    parts = split_paragraphs("(1) Erstens. § 20 (2) gilt. (2) Zweitens (4,0).")
    assert parts == ["(1) Erstens. § 20 (2) gilt.", "(2) Zweitens (4,0)."]


def test_program_is_read_from_the_question():
    programs = ["Medieninformatik (B.Sc.)", "Medieninformatik (M.Sc.)", MB]
    assert programs_in_question("Wie lange dauert Medieninformatik?", programs) == programs[:2]
    assert programs_in_question("Wie lange dauert der Master Medieninformatik?", programs) == [programs[1]]
    assert programs_in_question("Wie lange habe ich Zeit?", programs) == []


def test_same_rule_everywhere_is_answered_directly():
    service, chat = _service()
    r = service.ask("Kann ich die Klausur wiederholen, wiederholt werden?", mode="bm25_de")
    assert not r.needs_program and set(r.applies_to) == {MB, BW}
    assert len(chat.calls) == 1


def test_different_rule_asks_back():
    service, chat = _service()
    r = service.ask("Bearbeitungszeit der Arbeit in Wochen?", mode="bm25_de")
    assert r.needs_program and set(r.options) == {MB, BW}
    assert len(chat.calls) == 1  # only the small on-topic check, no answer was written


def test_off_topic_question_is_declined_instead_of_asking_back():
    service, chat = _service()
    chat.reply = "NEIN"
    r = service.ask("Bearbeitungszeit der Arbeit in Wochen?", mode="bm25_de")
    assert not r.needs_program and not r.answered and r.answer == NO_ANSWER_DE


def test_citation_with_paragraph_inside_the_brackets_counts():
    assert used_citations("A [1, § 22 Abs. 1 und 2]. B [2, 3]. C [9].", n_sources=3) == [1, 2, 3]


def test_chosen_program_only_uses_that_program():
    service, _ = _service()
    r = service.ask("Bearbeitungszeit der Arbeit in Wochen?", mode="bm25_de", program=BW)
    assert not r.needs_program and {h.doc_id for h in r.hits} == {"be"}
    assert "12 Wochen" in r.hits[0].text
