"""Command line entry points.

  python -m app.cli inspect data/raw/some.pdf          # check § detection, no services needed
  python -m app.cli ingest data/raw [--force] [--recreate-index]
  python -m app.cli search "Wie oft kann ich eine Prüfung wiederholen?" --mode hybrid
  python -m app.cli eval eval/questions.jsonl [--modes bm25_std bm25_de dense hybrid]
  python -m app.cli start-dates                        # which start date was found for each program?
  python -m app.cli draft-questions eval/questions.draft.jsonl --sections 30
"""

import argparse
import logging
from pathlib import Path

from app.config import get_settings
from app.retrieval.retriever import MODES


def _components():
    from app.db import make_session_factory
    from app.llm import AzureEmbedder
    from app.retrieval.opensearch_store import OpenSearchStore

    s = get_settings()
    store = OpenSearchStore(s.opensearch_url, s.opensearch_index, s.embedding_dim)
    return s, make_session_factory(s.database_url), store, AzureEmbedder(s)


def _inspect(pdf: str, show_chunks: bool) -> None:
    from app.ingestion.chunker import chunk_document
    from app.ingestion.pdf_parser import parse_pdf

    s = get_settings()
    pages = parse_pdf(pdf)
    chunks = chunk_document(pages, "DOC", s.chunk_max_words, s.chunk_overlap_words)
    print(f"{len(pages)} pages, {sum(len(p.split()) for p in pages)} words, {len(chunks)} chunks\n")
    last = None
    for c in chunks:
        if c.section_id != last:
            n = sum(1 for x in chunks if x.section_id == c.section_id)
            print(f"{c.section_id:<14} p.{c.page_start:<3} {n} chunk(s)  {c.section_title[:70]}")
            last = c.section_id
        if show_chunks:
            print(f"    [{c.chunk_index}] {c.word_count} words: {c.body[:150]}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name in ("opensearch", "httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(prog="app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    pn = sub.add_parser("inspect", help="show the sections and chunks found in one PDF (offline)")
    pn.add_argument("pdf")
    pn.add_argument("--chunks", action="store_true", help="also print every chunk")

    pi = sub.add_parser("ingest", help="parse, chunk, embed and index all PDFs in a folder")
    pi.add_argument("folder")
    pi.add_argument("--force", action="store_true", help="re-ingest even unchanged files")
    pi.add_argument("--recreate-index", action="store_true", help="drop and rebuild the OpenSearch index")

    ps = sub.add_parser("search", help="run one query and print the hits")
    ps.add_argument("query")
    ps.add_argument("--mode", default="hybrid", choices=sorted(MODES))
    ps.add_argument("--top-k", type=int, default=5)

    pe = sub.add_parser("eval", help="compare retrieval modes on labeled questions")
    pe.add_argument("questions")
    pe.add_argument("--modes", nargs="+", default=list(MODES), choices=sorted(MODES))
    pe.add_argument("--out", default="results")

    pa = sub.add_parser("eval-answers", help="ask the bot every question and write a table for grading")
    pa.add_argument("questions")

    pg = sub.add_parser("grade-report", help="count the grades you filled in")
    pg.add_argument("table")

    pt = sub.add_parser("eval-attacks", help="test the prompt-injection protection")
    pt.add_argument("attacks")

    sub.add_parser("start-dates", help="show the start date found in each Übergangsbestimmungen")

    pd = sub.add_parser("draft-questions", help="let the LLM draft evaluation questions to review")
    pd.add_argument("out")
    pd.add_argument("--sections", type=int, default=30)

    sub.add_parser("training-data", help="let the LLM write training questions for LoRA")

    args = p.parse_args()

    if args.cmd == "inspect":
        _inspect(args.pdf, args.chunks)
        return

    if args.cmd == "grade-report":
        from app.evaluation.answers import grade_report

        report = grade_report(args.table)
        Path(args.table).with_suffix(".md").write_text(report, encoding="utf-8")
        print(report)
        return

    settings, session_factory, store, embedder = _components()

    if args.cmd == "ingest":
        from app.ingestion.pipeline import IngestionPipeline

        store.ensure_index(recreate=args.recreate_index)
        if args.recreate_index:
            args.force = True  # the index is empty now, so everything must be re-indexed
        pipe = IngestionPipeline(
            session_factory, store, embedder, settings.chunk_max_words, settings.chunk_overlap_words
        )
        r = pipe.ingest_folder(args.folder, force=args.force)
        print(f"added={len(r.added)} updated={len(r.updated)} skipped={len(r.skipped)} failed={len(r.failed)}")
        print(f"chunks written: {r.chunks_written}, chunks in index: {store.count()}")
        if r.failed:
            print("failed:", ", ".join(r.failed))

    elif args.cmd == "search":
        from app.retrieval.retriever import Retriever

        retriever = Retriever(store, embedder, settings.rrf_k, settings.candidate_multiplier)
        for i, h in enumerate(retriever.search(args.query, args.mode, args.top_k), start=1):
            print(f"{i}. {h.doc_title} | {h.section_id} {h.section_title} | S. {h.page_start} | {h.ranks}")
            print("   ", h.text[:200].replace("\n", " "))

    elif args.cmd == "start-dates":
        from app.clarify import start_rule

        for program in store.programs():
            rule = start_rule(store.transition_chunks(program))
            print(f"{program:<60} {f'{rule[0]:%d.%m.%Y}  {rule[1].section_id}' if rule else 'NOT FOUND'}")

    elif args.cmd == "eval-attacks":
        from app.evaluation.attacks import run_attacks
        from app.llm import AzureChat
        from app.retrieval.retriever import Retriever

        retriever = Retriever(store, embedder, settings.rrf_k, settings.candidate_multiplier)
        path = run_attacks(retriever, AzureChat(settings), args.attacks)
        print(path.read_text(encoding="utf-8"))

    elif args.cmd == "eval-answers":
        from app.answer import AnswerService
        from app.evaluation.answers import run_answers
        from app.llm import AzureChat
        from app.retrieval.retriever import Retriever

        retriever = Retriever(store, embedder, settings.rrf_k, settings.candidate_multiplier)
        path = run_answers(AnswerService(retriever, AzureChat(settings)), args.questions)
        print(f"saved to {path}. Now fill in the column 'grade'.")

    elif args.cmd == "eval":
        from app.evaluation.runner import run_evaluation
        from app.retrieval.retriever import Retriever

        retriever = Retriever(store, embedder, settings.rrf_k, settings.candidate_multiplier)
        config = {
            "chunk_max_words": settings.chunk_max_words,
            "embedding": settings.azure_openai_embedding_deployment,
            "dim": settings.embedding_dim,
            "rrf_k": settings.rrf_k,
        }
        path = run_evaluation(retriever, args.questions, args.modes, args.out, config)
        print(path.read_text(encoding="utf-8"))
        print(f"saved to {path}")

    elif args.cmd == "training-data":
        from app.evaluation.training_data import write_training_data
        from app.llm import AzureChat

        tests = ["eval/dev.jsonl", "eval/final.jsonl"]
        print(write_training_data(session_factory, AzureChat(settings), embedder, tests, "data/lora"))

    elif args.cmd == "draft-questions":
        from app.evaluation.draft_questions import draft_questions
        from app.llm import AzureChat

        path = draft_questions(session_factory, AzureChat(settings), args.out, args.sections)
        print(f"drafts written to {path} – review them before use")


if __name__ == "__main__":
    main()
