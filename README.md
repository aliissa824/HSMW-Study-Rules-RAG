# HSMW Study Rules Assistant

A RAG system that answers questions about the study and exam regulations (Studien- und Prüfungsordnungen) of Hochschule Mittweida. Answers are in German or English and cite the § and page they come from.

> "Wie oft darf ich eine Prüfung wiederholen?" → a short answer plus sources in the form **[1] SPO Maschinenbau – § … Wiederholung …, S. …**

Why this is a real problem: the rules are spread over dozens of long PDFs, each degree program has its own version, and students mostly ask in their own words ("I failed Mathe 1 twice, what now?") rather than in the legal wording of the document.

## What makes it more than a tutorial RAG

| | Typical tutorial | This project |
|---|---|---|
| Chunking | every N tokens | along the document's own structure: § → paragraph "(1)" → max 300 words, table of contents removed, combined SO+PO documents split into parts |
| Keyword search | English/standard analyzer | German analyzer (stemming, umlaut normalization) + 4-gram field for compound words like *Wiederholungsprüfung* |
| Retrieval | vector search only | BM25, dense and hybrid (Reciprocal Rank Fusion), switchable per request |
| Answers | free text | numbered sources, citations checked against what was really retrieved, a fixed "not in the documents" answer |
| Quality | "looks good" | labeled question set, Recall@k / MRR / nDCG with bootstrap confidence intervals, broken down by question type |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDFs + manifest.csv] --> B[PyMuPDF parse<br/>remove headers/footers<br/>fix hyphenation]
        B --> C[§-aware chunker]
        C --> D[Azure OpenAI<br/>embeddings]
    end
    C --> P[(Postgres<br/>documents, chunks,<br/>query logs)]
    D --> O[(OpenSearch<br/>BM25 de/std/ngram<br/>+ HNSW vectors)]
    Q[Question] --> R{Retriever<br/>bm25 · dense · hybrid RRF}
    O --> R
    R --> G[Azure OpenAI chat<br/>numbered sources]
    G --> AN[Answer + § citations]
    AN --> P
```

**Stack:** Python 3.12 · FastAPI · OpenSearch 2.19 · PostgreSQL 16 · Azure OpenAI (gpt-4o-mini, text-embedding-3-small) · Docker Compose · pytest · GitHub Actions

## Results

*To be filled in from `results/retrieval_*.md` after running the evaluation on the real question set. No numbers here until they are measured.*

| Mode | Recall@5 | MRR@10 (95% CI) | nDCG@10 |
|---|---|---|---|
| bm25_std | | | |
| bm25_de | | | |
| bm25_de_ngram | | | |
| dense | | | |
| hybrid | | | |
| hybrid_ngram | | | |

Question set: *N* questions, LLM-drafted and **manually checked** against the PDFs, plus hand-written ones. Categories: keyword, paraphrase, English, multi-section.

## Quick start

Requirements: Docker Desktop (WSL2 on Windows works), an Azure OpenAI resource with a chat and an embedding deployment.

```bash
git clone https://github.com/aliissa824/hsmw-study-rules-rag.git
cd hsmw-study-rules-rag
cp .env.example .env              # fill in the Azure values

# put the PDFs into data/raw/ (download links are in data/raw/manifest.csv)
make up                           # Postgres + OpenSearch + API
make ingest                       # parse, chunk, embed, index
open http://localhost:8000        # simple web UI   (API docs: /docs)
```

Try the API directly:

```bash
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Wie oft kann ich eine Modulprüfung wiederholen?", "mode": "hybrid"}'
```

Check how a PDF is split, without any services or keys:

```bash
python -m app.cli inspect data/raw/SPO_Maschinenbau_Bachelor.pdf
```

## Evaluation

```bash
python -m app.cli draft-questions eval/questions.draft.jsonl --sections 30   # optional head start
# review the drafts, fix them, add your own → eval/questions.jsonl
make eval                                                                     # all modes, report in results/
```

Labels are **sections** (doc + §), not chunk ids, so the same questions stay valid when the chunk size or the embedding model changes. That makes it cheap to run experiments such as chunk size 150 vs 300 vs 500 words.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | service status |
| GET | `/documents` | ingested documents |
| POST | `/search` | retrieval only, shows the rank of each hit in BM25 and dense |
| POST | `/ask` | retrieval + answer with citations, logged to Postgres |

## Project layout

```
app/
  ingestion/   pdf_parser.py, chunker.py (§ detection), pipeline.py (idempotent, SHA-256)
  retrieval/   index_config.py (German analyzers), opensearch_store.py, fusion.py (RRF), retriever.py
  evaluation/  metrics.py, runner.py, draft_questions.py
  answer.py    prompt + citation handling        llm.py   Azure OpenAI clients
  main.py      FastAPI app                       cli.py   ingest / inspect / search / eval
tests/         offline tests with fake OpenSearch and LLM (run in CI)
```

## Limitations

- Not legal advice. The original document is always binding.
- Scanned PDFs are not supported yet (no OCR).
- Old and new versions of a regulation are both indexed; the answer can mix them if the metadata does not separate them.

## Roadmap

- [ ] Cross-encoder reranker (e.g. `bge-reranker-v2-m3`) as an extra mode
- [ ] Answer-level evaluation: faithfulness and citation precision (LLM-as-judge, checked by hand on a sample)
- [ ] Query rewriting for vague questions, agent that asks back for the degree program
- [ ] Tracing (Langfuse) and caching (Redis)

## Credits

The overall architecture (FastAPI + OpenSearch hybrid search + Postgres in Docker Compose) is inspired by the open-source course [jamwithai/production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course) (MIT). This repository is a separate implementation for a different domain: German regulations, structure-aware chunking, German analyzers, Python-side RRF and the evaluation harness were written for this project.

## License

MIT
