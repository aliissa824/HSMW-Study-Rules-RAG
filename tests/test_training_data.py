import json

from app.evaluation import training_data
from app.evaluation.training_data import parse_reply, write_training_data
from tests.fakes import FakeChat, FakeEmbedder

TEST_QUESTION = "zzzz zzzz"
REPLY = json.dumps({"de": ["Wie oft darf ich nochmal?", TEST_QUESTION], "en": ["How often can I retry?"]})


def test_training_questions_never_contain_a_test_question(ingested, session_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(training_data, "MIN_WORDS", 5)  # the test PDF is short
    tests = tmp_path / "final.jsonl"
    tests.write_text(json.dumps({"id": "f1", "question": TEST_QUESTION, "relevant": []}), encoding="utf-8")
    chat = FakeChat(REPLY)
    counts = write_training_data(session_factory, chat, FakeEmbedder(), [str(tests)], tmp_path / "lora")

    rows = [json.loads(x) for x in (tmp_path / "lora" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and TEST_QUESTION not in {r["question"] for r in rows}
    assert counts["too close to a test question"] == len(chat.calls)

    # a second run only asks for what is missing
    asked = len(chat.calls)
    write_training_data(session_factory, chat, FakeEmbedder(), [str(tests)], tmp_path / "lora")
    assert len(chat.calls) == asked


def test_broken_reply_gives_no_questions():
    assert parse_reply("Sorry, no JSON") == []
    assert parse_reply('```json\n{"de": ["a?"], "en": ["b?"]}\n```') == [("de", "a?"), ("en", "b?")]
