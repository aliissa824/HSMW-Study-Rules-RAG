import json

import pytest

from app.answer import NO_ANSWER_EN, AnswerService
from app.evaluation.answers import grade_report, run_answers
from app.retrieval.retriever import Retriever
from tests.fakes import FakeChat

DOC, PROGRAM = "po-ba-angewandte-mathematik", "Angewandte Mathematik (B.Sc.)"


class Chat(FakeChat):
    """Answers questions about retakes and declines everything else, in English."""

    def complete(self, messages):
        self.reply = "Zweimal [1]." if "wiederholt" in messages[-1]["content"].split("Frage:")[-1] else NO_ANSWER_EN
        return super().complete(messages)


def test_answers_are_written_graded_and_counted(ingested, tmp_path):
    store, embedder = ingested
    rows = [
        {"id": "q1", "question": "Wie oft können Modulprüfungen wiederholt werden?", "program": PROGRAM,
         "relevant": [{"doc_id": DOC, "section_id": "§ 4"}], "expected": "zweimal"},
        {"id": "q2", "question": "Is there parking?", "program": PROGRAM, "relevant": [], "expected": "-"},
    ]
    qfile = tmp_path / "small.jsonl"
    qfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    path = run_answers(AnswerService(Retriever(store, embedder), Chat()), qfile, tmp_path)
    text = path.read_text(encoding="utf-8-sig")
    assert ";declined;" in text  # an English "not found" is recognised too

    with pytest.raises(ValueError, match="q1"):  # q1 has no grade yet
        grade_report(path)

    line = next(x for x in text.splitlines() if x.startswith("q1"))
    path.write_text(text.replace(line, line[:-2] + ";Complete;"), encoding="cp1252")  # like Excel
    report = grade_report(path)
    assert "**2 of 2 good**" in report
    assert "| the regulations answer | 1 | 0 | 0 | 0 |" in report
