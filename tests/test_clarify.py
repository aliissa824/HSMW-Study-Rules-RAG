from app.answer import NO_ANSWER_DE, AnswerService, used_citations
from app.clarify import programs_in_question, question_language, same_rule, split_paragraphs, start_rule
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



def test_question_language_with_mixed_words():
    assert question_language("How long is my Praktikum?") == "en"
    assert question_language("I missed my Klausur, what do I need to hand in?") == "en"
    assert question_language("Kann ich mein Meeting mit dem Prof absagen?") == "de"
    assert question_language("Regelstudienzeit?") == "de"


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
    assert not r.needs_program and not r.answered and NO_ANSWER_DE in r.answer


def test_citation_with_paragraph_inside_the_brackets_counts():
    assert used_citations("A [1, § 22 Abs. 1 und 2]. B [2, 3]. C [9].", n_sources=3) == [1, 2, 3]


def test_chosen_program_only_uses_that_program():
    service, _ = _service()
    r = service.ask("Bearbeitungszeit der Arbeit in Wochen?", mode="bm25_de", program=BW)
    assert not r.needs_program and {h.doc_id for h in r.hits} == {"be"}
    assert "12 Wochen" in r.hits[0].text


def _chunk(text, title="Übergangsbestimmungen", program=BW):
    return {
        "chunk_id": f"{program}:9", "doc_id": "x", "doc_title": program, "program": program, "section_id": "§ 35",
        "section_title": title, "chunk_index": 9, "page_start": 24, "page_end": 24,
        "text": f"{program} – § 35 {title}\n{text}", "embedding": [0.0] * 26,
    }


def test_start_date_is_read_from_real_spellings():
    def day(text):
        rule = start_rule([_chunk(text)])
        return rule and rule[0].isoformat()

    assert day("die ihr Studium vor dem 01 .09 .2025 aufgenommen haben, Ordnung vom 23. September 2026") == "2025-09-01"
    assert day("am oder nach dem 1. September 2018 und vor dem 1. September 2025 aufgenommen") == "2025-09-01"
    assert day("on or after 1 March 2017. (2) For students who began before 1 September 2020") == "2020-09-01"
    assert day("Diese Ordnung wird veröffentlicht.") is None


def test_start_date_question_then_answer_or_honest_no():
    service, _ = _service()
    service.retriever.store.index_chunks([_chunk("Wer vor dem 01.09.2025 begonnen hat, nutzt die alte Ordnung.")])
    question = "Bearbeitungszeit der Arbeit in Wochen?"

    asked = service.ask(question, mode="bm25_de", program=BW)
    assert asked.needs_start and asked.start_cutoff == "01.09.2025" and not asked.answered

    new = service.ask(question, mode="bm25_de", program=BW, started_before=False)
    assert new.answered and not new.needs_start

    old = service.ask(question, mode="bm25_de", program=BW, started_before=True)
    assert not old.answered and old.citations[0].section.startswith("§ 35")
