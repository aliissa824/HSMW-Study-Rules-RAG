from fastapi.testclient import TestClient

from app.answer import NO_ANSWER_DE, AnswerService, build_messages, used_citations
from app.config import Settings
from app.db import QueryLog
from app.main import Services, create_app
from app.retrieval.retriever import Retriever
from tests.fakes import FakeChat


def test_used_citations_ignores_invalid_numbers_and_repeats():
    assert used_citations("A [2]. B [1][2]. C [7].", n_sources=3) == [2, 1]


def test_prompt_contains_numbered_sources_with_section_and_page(ingested):
    store, embedder = ingested
    hits = Retriever(store, embedder).search("Prüfungsausschuss", "bm25_de", 2)
    messages = build_messages("Wer organisiert die Prüfungen?", hits)
    user = messages[1]["content"]
    assert user.startswith("Quellen:\n\n[1] PO Angewandte Mathematik (B.Sc.) | § 3 Prüfungsausschuss | S. 2")
    assert "Frage: Wer organisiert die Prüfungen?" in user
    assert NO_ANSWER_DE in messages[0]["content"]


def test_answer_maps_citations_to_sections(ingested):
    store, embedder = ingested
    service = AnswerService(Retriever(store, embedder), FakeChat())
    result = service.ask("Wie oft kann ich eine Modulprüfung wiederholen?", mode="bm25_de")
    assert result.answered
    assert result.citations[0].section == "§ 4 Wiederholung von Prüfungsleistungen"
    assert result.citations[0].source_url == "https://example.org/po.pdf"


def test_no_answer_is_flagged(ingested):
    store, embedder = ingested
    service = AnswerService(Retriever(store, embedder), FakeChat(reply=NO_ANSWER_DE))
    assert service.ask("Wie viel kostet die Mensa?", mode="dense").answered is False


def _client(ingested, session_factory) -> TestClient:
    store, embedder = ingested
    retriever = Retriever(store, embedder)
    services = Services(Settings(), session_factory, store, retriever, AnswerService(retriever, FakeChat()))
    return TestClient(create_app(services))


def test_api_end_to_end(ingested, session_factory):
    with _client(ingested, session_factory) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/").status_code == 200

        docs = client.get("/documents").json()
        assert docs[0]["id"] == "po-ba-angewandte-mathematik"

        r = client.post("/search", json={"query": "Regelstudienzeit Semester", "mode": "bm25_de", "top_k": 2})
        assert r.status_code == 200 and r.json()["hits"][0]["section"] == "§ 2 Regelstudienzeit"

        r = client.post("/ask", json={"question": "Wie oft darf ich eine Modulprüfung wiederholen?"})
        body = r.json()
        assert r.status_code == 200 and body["citations"][0]["number"] == 1
        assert set(body["timings"]) == {"retrieval_ms", "generation_ms"}

        assert client.post("/ask", json={"question": "Hallo?", "mode": "magic"}).status_code == 422

    with session_factory() as s:
        assert s.query(QueryLog).count() == 1
        log = s.query(QueryLog).one()
        assert log.question == "(not stored)" and log.answer is None  # privacy by default
