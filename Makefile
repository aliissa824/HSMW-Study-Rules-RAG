.PHONY: up down logs ingest eval test lint

up:            ## start Postgres, OpenSearch and the API
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

ingest:        ## parse, chunk, embed and index every PDF in data/raw
	docker compose exec api python -m app.cli ingest data/raw

eval:          ## compare all retrieval modes on the labeled question set
	docker compose exec api python -m app.cli eval eval/questions.jsonl

test:
	pytest -q

lint:
	ruff check app tests
