"""PDF folder -> Postgres (documents, chunks) -> embeddings -> OpenSearch.

Ingestion is idempotent: each file's SHA-256 is stored, so running it again only processes new or
changed PDFs. A changed PDF replaces its old chunks in both Postgres and OpenSearch.
"""

import csv
import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy.orm import Session, sessionmaker

from app.db import Chunk, Document
from app.guard import hidden_instruction
from app.ingestion.chunker import chunk_document
from app.ingestion.pdf_parser import parse_pdf

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class Store(Protocol):
    def ensure_index(self, recreate: bool = False) -> None: ...
    def delete_document(self, doc_id: str) -> None: ...
    def index_chunks(self, docs: list[dict]) -> None: ...


@dataclass
class DocMeta:
    title: str
    program: str | None = None
    doc_type: str | None = None
    source_url: str | None = None


def slugify(name: str) -> str:
    name = unicodedata.normalize("NFKD", name.replace("ß", "ss")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(folder: Path) -> dict[str, DocMeta]:
    """Optional manifest.csv next to the PDFs: filename,title,program,doc_type,source_url"""
    path = folder / "manifest.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {
            row["filename"].strip(): DocMeta(
                title=row.get("title", "").strip() or Path(row["filename"]).stem,
                program=(row.get("program") or "").strip() or None,
                doc_type=(row.get("doc_type") or "").strip() or None,
                source_url=(row.get("source_url") or "").strip() or None,
            )
            for row in csv.DictReader(f)
            if row.get("filename")
        }


@dataclass
class IngestReport:
    added: list[str]
    updated: list[str]
    skipped: list[str]
    failed: list[str]
    chunks_written: int


class IngestionPipeline:
    def __init__(
        self,
        session_factory: sessionmaker,
        store: Store,
        embedder: Embedder,
        max_words: int = 300,
        overlap_words: int = 50,
    ):
        self.session_factory = session_factory
        self.store = store
        self.embedder = embedder
        self.max_words = max_words
        self.overlap_words = overlap_words

    def ingest_folder(self, folder: str | Path, force: bool = False) -> IngestReport:
        folder = Path(folder)
        manifest = load_manifest(folder)
        self.store.ensure_index()
        report = IngestReport([], [], [], [], 0)

        for pdf in sorted(folder.glob("*.pdf")):
            try:
                status, n = self.ingest_file(pdf, manifest.get(pdf.name), force=force)
            except Exception:
                logger.exception("failed to ingest %s", pdf.name)
                report.failed.append(pdf.name)
                continue
            getattr(report, status).append(pdf.name)
            report.chunks_written += n
        return report

    def ingest_file(self, pdf: Path, meta: DocMeta | None = None, force: bool = False) -> tuple[str, int]:
        meta = meta or DocMeta(title=pdf.stem.replace("_", " "))
        doc_id = slugify(pdf.stem)
        digest = sha256_of(pdf)

        with self.session_factory() as session:
            existing = session.get(Document, doc_id)
            if existing and existing.sha256 == digest and not force:
                logger.info("unchanged, skipping %s", pdf.name)
                return "skipped", 0

            pages = parse_pdf(pdf)
            chunks = chunk_document(pages, meta.title, self.max_words, self.overlap_words)
            if not chunks:
                raise ValueError(f"no text extracted from {pdf.name} (scanned PDF? needs OCR)")
            for c in chunks:
                if found := hidden_instruction(c.text):  # indirect prompt injection
                    raise ValueError(f"possible instruction to the AI in {pdf.name}, {c.section_id}: {found!r}")

            vectors = self.embedder.embed_texts([c.text for c in chunks])
            status = "updated" if existing else "added"
            self._save(session, existing, doc_id, pdf, digest, meta, len(pages), chunks)

        self.store.delete_document(doc_id)
        self.store.index_chunks(
            [
                {
                    "chunk_id": f"{doc_id}:{c.chunk_index}",
                    "doc_id": doc_id,
                    "doc_title": meta.title,
                    "program": meta.program,
                    "doc_type": meta.doc_type,
                    "source_url": meta.source_url,
                    "section_id": c.section_id,
                    "section_title": c.section_title,
                    "chunk_index": c.chunk_index,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "text": c.text,
                    "embedding": v,
                }
                for c, v in zip(chunks, vectors, strict=True)
            ]
        )
        logger.info("%s %s: %d pages, %d chunks", status, pdf.name, len(pages), len(chunks))
        return status, len(chunks)

    @staticmethod
    def _save(session: Session, existing, doc_id, pdf, digest, meta, num_pages, chunks) -> None:
        if existing:
            session.delete(existing)
            session.flush()
        doc = Document(
            id=doc_id,
            filename=pdf.name,
            sha256=digest,
            title=meta.title,
            program=meta.program,
            doc_type=meta.doc_type,
            source_url=meta.source_url,
            num_pages=num_pages,
            num_chunks=len(chunks),
        )
        doc.chunks = [
            Chunk(
                id=f"{doc_id}:{c.chunk_index}",
                chunk_index=c.chunk_index,
                section_id=c.section_id,
                section_title=c.section_title,
                page_start=c.page_start,
                page_end=c.page_end,
                text=c.text,
                word_count=c.word_count,
            )
            for c in chunks
        ]
        session.add(doc)
        session.commit()
