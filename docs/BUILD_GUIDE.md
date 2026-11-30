# Build guide

Work through this in order. Each step ends with a check, so you know it works before you move on.
Write your notes for each step by hand. They are your interview prep.

---

## Step 0 – Put it on GitHub

1. Create an empty repo `hsmw-study-rules-rag` on GitHub (no README, no license, both are included).
2. Unzip the project in WSL2 (e.g. `~/projects/hsmw-study-rules-rag`), then:

```bash
git init -b main
git add .
git commit -m "Initial version: ingestion, hybrid retrieval, cited answers, evaluation harness"
git remote add origin git@github.com:aliissa824/hsmw-study-rules-rag.git
git push -u origin main
```

**Check:** the Actions tab shows a green CI run (ruff + 30+ tests).

## Step 1 – Run the tests locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

**Check:** all tests pass. They use fakes, so no Docker or Azure is needed yet.

## Step 2 – Get the PDFs and check the chunker

1. Download the Studien-/Prüfungsordnungen from the HSMW website and Moodle into `data/raw/`.
   Start with 5–10 documents: your own program, Maschinenbau, Informatik, Medieninformatik, a master's program.
2. Add one line per file to `data/raw/manifest.csv` (title, program, doc_type, source_url).
3. For each PDF:

```bash
python -m app.cli inspect data/raw/<file>.pdf
```

**Check:** the list shows § 1, § 2, … in order, with real titles, and the page numbers match the PDF.
If something looks wrong (missing §, a sentence used as a title, wrong page), open the PDF next to the
output and fix the rule in `app/ingestion/chunker.py`, then add a test with that exact text in
`tests/test_ingestion.py`. **Every real-PDF problem you fix is something to talk about in an interview.**

Things to look for:
- Combined documents (SO + PO in one file) should show `SO § 1 …` and `PO § 1 …`.
- A scanned PDF gives 0 words. Leave it out for now (OCR is on the roadmap).

## Step 3 – Azure OpenAI

In Azure AI Foundry create two deployments: a chat model (gpt-4o-mini is cheap and good enough) and
`text-embedding-3-small`. Copy endpoint, key and the two **deployment names** into `.env`.

Cost for orientation: embedding 10 regulations of ~30 pages is about 300k tokens, a few cents.

## Step 4 – Start the services and ingest

```bash
make up          # first start takes a few minutes (OpenSearch image is ~1 GB)
curl localhost:8000/health
make ingest
```

If OpenSearch exits right away on WSL2, run this once in WSL and restart Docker:
`sudo sysctl -w vm.max_map_count=262144`

**Check:** `ingest` prints `added=N failed=0`, and `curl localhost:8000/documents` lists your documents.
Run `make ingest` again: everything should be `skipped` (that is the SHA-256 check working).

## Step 5 – Ask questions

Open http://localhost:8000 and try:
- a question using the document's words ("Regelstudienzeit")
- one in your own words ("how long does my degree take?")
- one in English
- one the documents can't answer ("Wann hat die Mensa offen?"). It must say it finds nothing.

Switch the mode in the dropdown and compare. Under "Gefundene Abschnitte" you see the rank of each hit
in BM25 and dense (`{"bm25": 3, "dense": 1}`): that is RRF at work.

**Check:** citations point to the right § and page when you open the PDF.

## Step 6 – Build the question set (the most important step)

```bash
docker compose exec api python -m app.cli draft-questions eval/questions.draft.jsonl --sections 30
```

Then, by hand:
1. Go through every draft. Delete bad ones, fix wording, fix the `section_id` if another § fits better.
2. Add 20+ questions of your own, the way students really ask, including vague ones.
3. Add `multi_section` questions where two § are relevant (list both).
4. Target: 60–100 questions, balanced over categories. Save as `eval/questions.jsonl`.

## Step 7 – Run the comparison

```bash
make eval
```

You get `results/retrieval_<date>.md`. Copy the table into the README **with the real numbers**.
Then write 3–5 sentences under it about what you see, for example:
- Does the German analyzer beat the standard one? By how much, and is it outside the confidence interval?
- Is dense better for paraphrase and English questions, BM25 for keyword questions?
- Does hybrid win overall? Which questions does every mode miss, and why?

Good follow-up experiments (each is one row in a second table):
- `CHUNK_MAX_WORDS=150 / 300 / 500` (re-ingest with `--recreate-index` each time)
- `RRF_K=10 / 60`
- `EMBEDDING_DIM=512` vs 1536 (text-embedding-3 supports shorter vectors)

## Step 8 – Polish for the CV

- Record a 20-second GIF of the web UI answering a question, put it at the top of the README.
- Pin the repo on your GitHub profile.
- CV line, once you have the numbers, for example:
  *"Built a German RAG assistant for university regulations (FastAPI, OpenSearch, Postgres, Azure OpenAI,
  Docker); structure-aware chunking and hybrid BM25+vector retrieval improved MRR@10 from X to Y on a
  hand-checked set of N questions."*

---

## Interview notes: why it is built this way

**Why chunk by §?** Students and staff refer to rules by §. A chunk that stops halfway through § 12 and
continues with § 13 mixes two rules, and the answer can quote the wrong one. Every chunk also gets the
document title and § title in front, so the vector and the keywords "know" the context.

**Why keep BM25 when we have embeddings?** Exact terms matter in regulations: "Regelstudienzeit",
"§ 20", "Freiversuch". Embeddings are good with paraphrases but can miss rare exact terms. BM25 is the
opposite. RRF combines both using only ranks, so no score scaling is needed.

**Why RRF in Python and not in OpenSearch?** It is 15 lines, easy to test, works with any OpenSearch
version, and shows each hit's rank in both lists, which makes debugging easy.

**Why a German analyzer and n-grams?** The standard analyzer treats "Prüfung" and "Prüfungen" as
different words. The light German stemmer fixes that. German compounds ("Wiederholungsprüfung") are a
second problem; 4-grams let a search for "Prüfung" match parts of the compound. The evaluation shows
whether this helps or only adds noise.

**Why label sections instead of chunks?** Chunk ids change whenever chunking changes. Section labels
stay valid, so you can compare chunk sizes on the same question set.

**Why bootstrap confidence intervals?** With 60–100 questions, a difference of 0.02 in MRR can be pure
chance. The interval shows which differences are real.

**Why Postgres if OpenSearch stores everything?** Postgres is the source of truth: document versions
(SHA-256), chunks and query logs. The search index can be dropped and rebuilt any time. The query log
is also where future evaluation questions come from: real user questions.

**What would you do next?** A reranker, answer-level evaluation (faithfulness, citation precision),
handling several versions of the same regulation, and asking back when the degree program is unclear.
