"""FastAPI app. All heavy objects are built once at startup and kept in a small container."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.answer import AnswerService
from app.config import Settings, get_settings
from app.db import Document, QueryLog, make_session_factory
from app.retrieval.retriever import MODES, Hit, Retriever
from app.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    DocumentOut,
    HitOut,
    SearchRequest,
    SearchResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


@dataclass
class Services:
    settings: Settings
    session_factory: sessionmaker
    store: object
    retriever: Retriever
    answers: AnswerService


def build_services(settings: Settings) -> Services:
    from app.llm import AzureChat, AzureEmbedder
    from app.retrieval.opensearch_store import OpenSearchStore

    store = OpenSearchStore(settings.opensearch_url, settings.opensearch_index, settings.embedding_dim)
    store.ensure_index()
    retriever = Retriever(store, AzureEmbedder(settings), settings.rrf_k, settings.candidate_multiplier)
    return Services(
        settings=settings,
        session_factory=make_session_factory(settings.database_url),
        store=store,
        retriever=retriever,
        answers=AnswerService(retriever, AzureChat(settings)),
    )


def _hit_out(h: Hit) -> HitOut:
    pages = str(h.page_start) if h.page_start == h.page_end else f"{h.page_start}-{h.page_end}"
    return HitOut(
        chunk_id=h.chunk_id,
        doc_id=h.doc_id,
        doc_title=h.doc_title,
        section=f"{h.section_id} {h.section_title}".strip(),
        pages=pages,
        score=round(h.score, 5),
        ranks=h.ranks,
        text=h.text,
        source_url=h.source_url,
    )


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(get_settings())
        yield

    app = FastAPI(
        title="HSMW Study Rules Assistant",
        description="Ask questions about Hochschule Mittweida study and exam regulations. Answers cite § and page.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    def check_mode(mode: str) -> None:
        if mode not in MODES:
            raise HTTPException(422, f"unknown mode '{mode}', choose one of {sorted(MODES)}")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        ping = getattr(s.store, "ping", None)
        opensearch_ok = bool(ping()) if ping else True
        return {"status": "ok" if opensearch_ok else "degraded", "opensearch": opensearch_ok}

    @app.get("/programs", response_model=list[str])
    def programs(request: Request):
        return svc(request).store.programs()

    @app.get("/documents", response_model=list[DocumentOut])
    def documents(request: Request):
        with svc(request).session_factory() as session:
            docs = session.scalars(select(Document).order_by(Document.title)).all()
            return [
                DocumentOut(
                    id=d.id,
                    title=d.title,
                    program=d.program,
                    doc_type=d.doc_type,
                    num_pages=d.num_pages,
                    num_chunks=d.num_chunks,
                    source_url=d.source_url,
                )
                for d in docs
            ]

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest, request: Request):
        check_mode(req.mode)
        hits = svc(request).retriever.search(req.query, req.mode, req.top_k, req.program)
        return SearchResponse(query=req.query, mode=req.mode, hits=[_hit_out(h) for h in hits])

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        check_mode(req.mode)
        s = svc(request)
        result = s.answers.ask(req.question, req.mode, req.top_k, req.program, req.started_before)

        try:  # logging must never break an answer
            with s.session_factory() as session:
                session.add(
                    QueryLog(
                        question=req.question if s.settings.log_questions else "(not stored)",
                        mode=req.mode,
                        retrieved_chunk_ids=[h.chunk_id for h in result.hits],
                        answer=result.answer if s.settings.log_questions else None,
                        latency_ms=result.latency_ms,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                    )
                )
                session.commit()
        except Exception:
            logger.exception("could not write query log")

        return AskResponse(
            answer=result.answer,
            answered=result.answered,
            citations=[CitationOut(**c.__dict__) for c in result.citations],
            sources=[_hit_out(h) for h in result.hits],
            mode=result.mode,
            latency_ms=round(result.latency_ms, 1),
            timings={k: round(v, 1) for k, v in result.timings.items()},
            needs_program=result.needs_program,
            options=result.options,
            applies_to=result.applies_to,
            needs_start=result.needs_start,
            start_cutoff=result.start_cutoff,
        )

    return app


app = create_app()
