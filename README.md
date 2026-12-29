# HSMW Study Rules Assistant

[![CI](https://github.com/aliissa824/HSMW-Study-Rules-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/aliissa824/HSMW-Study-Rules-RAG/actions/workflows/ci.yml)

Unofficial student project: ask a question about the exam rules of Hochschule Mittweida, in German or English, and get an answer with the § and page it comes from. The original regulation is always binding.

**53 of 60 answers were correct and complete** on a question set the bot had never seen. Below you also find what went wrong with the other 7.

![Demo](docs/demo.gif)


## The problem

Every degree program has its own regulation of 20 to 30 pages. They are almost copies of each other, but the small differences matter: you get **12 weeks** for a thesis in Betriebswirtschaft (B.A.) and **24 weeks** in Maschinenbau (Diplom). A normal chatbot over these PDFs happily answers with the rule of the wrong program.

So this bot asks back when it has to:

1. **Which program?** It compares the same § across all programs. If the rule is the same everywhere, it answers. If not, it shows buttons.
2. **When did you start?** Older students often follow an older regulation. If the bot does not have it, it says so instead of guessing.

Both decisions are made by plain, tested code and not by the language model.

## Results

30 questions, each asked in German and English. They were fixed before the first run and never used for tuning.

| | Correct and complete |
|---|---|
| German questions | 24 of 26 |
| English questions | 22 of 26 |
| Questions the regulations cannot answer (it should decline) | 7 of 8 |
| **Total** | **53 of 60** |

I checked every answer against the PDF. 51 of 52 answers cite the right §.

### What went wrong

- **3 answers contain a false statement.** The most serious one says an exam is "definitively failed" where § 22 only says "failed". The student would still have another attempt.
- **3 answers are incomplete**, and 1 question was declined although the answer is in § 20.
- A pattern: the small model sometimes makes a rule stricter than it is. Telling it not to in the prompt did not help. The planned fix is to show the exact sentence from the regulation, checked by code.

### Which search works best?

| Search | Right § first | Right § in top 5 | MRR@10 (95% CI) |
|---|---|---|---|
| BM25, standard | 23% | 40% | 0.33 (0.22–0.46) |
| BM25, German analyzer | 33% | 58% | 0.42 (0.30–0.54) |
| Hybrid, equal weights | 52% | 96% | 0.69 (0.59–0.78) |
| Vector search only | 62% | 98% | 0.78 (0.67–0.87) |
| **Hybrid, BM25 counts 10%** | **67%** | **100%** | **0.81 (0.73–0.89)** |

- Equal-weight hybrid was **worse** than vector search alone. Students write "Spickzettel", the regulation says "Täuschung", and BM25 only matches words.
- I set the rule for keeping BM25 before looking at the numbers. The 10% version passed on the practice questions and again on the final ones. The lead over vector search is small and the intervals overlap.
- With equal-weight hybrid, knowing the program lifted "right § in top 5" from 14 to 50 of 52 questions.
- With the final search, every question found the right § in the top 5 in **both** languages.

### Can a small open model replace Azure? (LoRA)

I fine-tuned `multilingual-e5-small` with LoRA and compared it on the same 52 final questions, vector search only:

| Embedding model | Right § first | Right § in top 5 | MRR@10 (95% CI) |
|---|---|---|---|
| Small open model | 54% | 90% | 0.67 (0.56–0.78) |
| **Small open model + LoRA** | **69%** | 92% | **0.79 (0.68–0.89)** |
| Azure `text-embedding-3-small` | 62% | **98%** | 0.78 (0.67–0.87) |

- LoRA trained only 221,184 of 118 million numbers (0.2%) on a free Colab GPU. The adapter is under 1 MB.
- `gpt-4.1-mini` wrote the 1,950 training questions. Another 156 were removed because they were too close to a test question.
- The regulations are almost copies of each other, so a § from another program is never used as a wrong answer in training.
- **I keep Azure in the app.** The language model reads the top 5, and there Azure finds 51 of 52 and LoRA 48 of 52. The difference on first place is too small to call a winner.
- The epoch was chosen on the practice questions, the final questions ran once. Notebook and adapter are in [`lora/`](lora).

### Prompt injection

| | Without guard | With guard |
|---|---|---|
| Attacks that worked | 7 of 23 | 0 of 23 |
| Harmless questions blocked | 0 of 20 | 0 of 20 |

The guard was improved with these attacks, so 0 of 23 is not a promise. (The report in `results/` counts 6 of 23 without the guard. In a seventh case the bot revealed its instructions in English, which my automatic check missed.) Code blocks obvious attacks and lets normal questions pass. Only suspicious ones cost a small extra model call. PDFs are scanned for hidden instructions before they are stored.

## How it works

```mermaid
flowchart LR
    PDF[PDFs] --> P[Parse and split by §] --> E[Embeddings] --> O[(OpenSearch)]
    P --> D[(PostgreSQL)]
    Q[Question] --> G{Guard}
    G -->|attack| X[Blocked]
    G --> S[Search]
    O --> S
    S --> C{Same rule in<br/>every program?}
    C -->|no| B[Ask: which program?]
    C -->|yes, or program known| T{Start date<br/>needed?}
    T -->|yes| B2[Ask: when did you start?]
    T -->|no| L[LLM writes the answer] --> A[Answer with § and page]
```

- **Splitting by §** instead of every N words, so each piece is one rule. In most of the PDFs the § headings are tiny pictures without text, so the parser restores the numbers.
- **Safe to run twice:** unchanged PDFs are skipped by their SHA-256 hash.
- **Privacy:** the text of questions is not stored by default. It is sent to Azure OpenAI to create the answer.

**Stack:** Python 3.12, FastAPI, OpenSearch 2.19, PostgreSQL 16, Azure OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`), Docker Compose, pytest, GitHub Actions

## Run it

You need Docker and an Azure OpenAI resource with a chat and an embedding deployment.

```bash
git clone https://github.com/aliissa824/HSMW-Study-Rules-RAG.git
cd HSMW-Study-Rules-RAG
cp .env.example .env        # add your Azure values
```

The PDFs belong to the university and are not in this repository. Download them with the links in [`data/raw/manifest.csv`](data/raw/manifest.csv) into `data/raw/`, using the file names from that list. Then:

```bash
docker compose up -d --build        # OpenSearch can take several minutes on a small laptop
docker compose exec api python -m app.cli ingest data/raw
```

Open http://localhost:8000, or http://localhost:8000/docs for the API.

### Repeat the measurements

```bash
docker compose exec api python -m app.cli eval eval/final.jsonl            # search
docker compose exec api python -m app.cli eval-answers eval/final.jsonl    # answers, then grade the CSV
docker compose exec api python -m app.cli eval-attacks eval/attacks.jsonl  # prompt injection
```

`eval/dev.jsonl` holds the 40 practice questions used while building (36 of 40 good in the last run). The graded answers are in [`results/`](results). The tests run without Docker or Azure: `pip install -e ".[dev]"` and then `pytest`.

## Known limits

- 8 regulations, without older versions. Students who started earlier usually get an honest "I don't have your rules". I plan to add the older versions.
- The April 2026 amendment to Applied Mathematics (B.Sc.) is not included yet, and the start date for Maschinenbau (Diplom) may be outdated.
- 60 answers are a small test, from a single run. The questions were written by me together with AI.

## Note

- Built with AI coding assistance.

MIT License
