from pathlib import Path

import pytest

from app.db import make_session_factory
from app.ingestion.pipeline import IngestionPipeline
from tests.fakes import FakeEmbedder, FakeStore
from tests.fixtures import write_fake_pdf


@pytest.fixture
def session_factory(tmp_path: Path):
    return make_session_factory(f"sqlite:///{tmp_path / 'test.db'}")


@pytest.fixture
def pdf_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "raw"
    folder.mkdir()
    write_fake_pdf(folder / "PO_BA_Angewandte_Mathematik.pdf")
    (folder / "manifest.csv").write_text(
        "filename,title,program,doc_type,source_url\n"
        "PO_BA_Angewandte_Mathematik.pdf,PO Angewandte Mathematik (B.Sc.),"
        "Angewandte Mathematik (B.Sc.),Prüfungsordnung,https://example.org/po.pdf\n",
        encoding="utf-8",
    )
    return folder


@pytest.fixture
def ingested(session_factory, pdf_folder):
    """A FakeStore and Postgres (sqlite) filled with the fake regulation."""
    store, embedder = FakeStore(), FakeEmbedder()
    pipe = IngestionPipeline(session_factory, store, embedder, max_words=60, overlap_words=10)
    pipe.ingest_folder(pdf_folder)
    return store, embedder
