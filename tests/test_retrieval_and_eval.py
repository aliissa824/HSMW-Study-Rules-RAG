import json

import pytest

from app.evaluation.metrics import bootstrap_ci, dedupe, hit_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from app.evaluation.runner import load_questions, run_evaluation
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.retriever import MODES, Retriever

DOC = "po-ba-angewandte-mathematik"


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == fused["b"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["a"] > fused["c"] > 0 and fused["c"] == fused["d"]


def test_rrf_order_is_deterministic_and_weights_work():
    assert [d for d, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == ["x", "y"]
    weighted = reciprocal_rank_fusion([["x"], ["y"]], weights=[1.0, 2.0])
    assert weighted[0][0] == "y"


def test_metrics():
    ranked = [("d", "§ 1"), ("d", "§ 4"), ("d", "§ 2")]
    rel = {("d", "§ 4")}
    assert hit_at_k(ranked, rel, 1) == 0 and hit_at_k(ranked, rel, 3) == 1
    assert mrr_at_k(ranked, rel, 10) == 0.5
    assert recall_at_k(ranked, {("d", "§ 4"), ("d", "§ 9")}, 3) == 0.5
    assert ndcg_at_k([("d", "§ 4")], rel, 10) == 1.0
    assert dedupe([("d", "§ 1"), ("d", "§ 1"), ("d", "§ 2")]) == [("d", "§ 1"), ("d", "§ 2")]
    lo, hi = bootstrap_ci([0.0, 1.0] * 20)
    assert lo < 0.5 < hi


@pytest.mark.parametrize("mode", list(MODES))
def test_every_mode_finds_the_repeat_rule(ingested, mode):
    store, embedder = ingested
    hits = Retriever(store, embedder).search("Wiederholung Modulprüfungen wiederholt", mode=mode, top_k=3)
    assert hits, mode
    if mode != "dense":  # the fake letter-count embedder is too crude to rank reliably
        assert hits[0].section_id == "§ 4"


def test_hybrid_records_ranks_from_both_lists(ingested):
    store, embedder = ingested
    hits = Retriever(store, embedder).search("Prüfungsausschuss Organisation", mode="hybrid", top_k=3)
    assert "bm25" in hits[0].ranks and "dense" in hits[0].ranks


def test_program_filter(ingested):
    store, embedder = ingested
    r = Retriever(store, embedder)
    assert r.search("Regelstudienzeit Semester", "bm25_de", 3, program="Maschinenbau (B.Eng.)") == []
    assert r.search("Regelstudienzeit Semester", "bm25_de", 3, program="Angewandte Mathematik (B.Sc.)")


def test_unknown_mode_raises(ingested):
    store, embedder = ingested
    with pytest.raises(ValueError):
        Retriever(store, embedder).search("x", mode="magic")


def test_evaluation_report(ingested, tmp_path):
    store, embedder = ingested
    qfile = tmp_path / "q.jsonl"
    rows = [
        {"id": "q1", "question": "Wie oft können Modulprüfungen wiederholt werden?",
         "relevant": [{"doc_id": DOC, "section_id": "§ 4"}], "category": "keyword"},
        {"id": "q2", "question": "Wie lange ist die Regelstudienzeit in Semester?",
         "relevant": [{"doc_id": DOC, "section_id": "§ 2"}], "category": "keyword"},
        {"id": "q3", "question": "Who organises the exams?",
         "relevant": [{"doc_id": DOC, "section_id": "§ 3"}], "category": "english"},
    ]
    qfile.write_text("// comment line\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    assert len(load_questions(qfile)) == 3

    md = run_evaluation(Retriever(store, embedder), qfile, ["bm25_de", "hybrid"], tmp_path / "out")
    report = md.read_text(encoding="utf-8")
    assert "| bm25_de |" in report and "| hybrid |" in report
    assert "MRR@10 by question type" in report
    assert md.with_suffix(".json").exists()


def test_evaluation_uses_the_program_and_skips_off_topic_questions(ingested, tmp_path):
    store, embedder = ingested
    rows = [
        {"id": "q1", "question": "Wie oft können Modulprüfungen wiederholt werden?", "category": "keyword",
         "program": "Angewandte Mathematik (B.Sc.)", "relevant": [{"doc_id": DOC, "section_id": "§ 4"}]},
        {"id": "q2", "question": "Wie oft können Modulprüfungen wiederholt werden?", "category": "keyword",
         "program": "Ein anderer Studiengang", "relevant": [{"doc_id": DOC, "section_id": "§ 4"}]},
        {"id": "q3", "question": "Wann öffnet die Mensa?", "relevant": [], "category": "off_topic"},
    ]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    path = run_evaluation(Retriever(store, embedder), qfile, ["bm25_de"], tmp_path / "out")
    report = path.read_text(encoding="utf-8")
    assert "2 labeled questions" in report
    assert "| the student's program | 0.500 |" in report and "| all programs | 1.000 |" in report


def test_language_pairs_are_compared_and_one_of_several_sections_is_enough(ingested, tmp_path):
    store, embedder = ingested
    here, missing = {"doc_id": DOC, "section_id": "§ 4"}, {"doc_id": DOC, "section_id": "§ 99"}
    rows = [
        {"id": "f1-de", "question": "Wie oft können Modulprüfungen wiederholt werden?", "relevant": [here, missing],
         "any_of": True},
        {"id": "f1-en", "question": "zzz qqq xxx", "relevant": [here, missing], "any_of": True},
    ]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    path = run_evaluation(Retriever(store, embedder), qfile, ["bm25_de"], tmp_path / "out")
    report = path.read_text(encoding="utf-8")
    assert "| bm25_de | 0 | 0 | 1 | 0 |" in report  # found in German only
    assert "| bm25_de | 0.500 | 0.500 | 0.500 |" in report  # one section is enough, so recall is not halved
