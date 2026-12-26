from pydantic import BaseModel, Field

from app.retrieval.retriever import MODES

ModeField = Field("hybrid_10", description=f"one of: {', '.join(MODES)}")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: str = ModeField
    top_k: int = Field(5, ge=1, le=50)
    program: str | None = None


class HitOut(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    pages: str
    score: float
    ranks: dict[str, int]
    text: str
    source_url: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    hits: list[HitOut]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: str = ModeField
    top_k: int = Field(5, ge=1, le=20)
    program: str | None = None
    started_before: bool | None = None  # did the student start before start_cutoff? None = unknown


class CitationOut(BaseModel):
    number: int
    doc_title: str
    section: str
    pages: str
    source_url: str | None
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    answered: bool
    citations: list[CitationOut]
    sources: list[HitOut]
    mode: str
    latency_ms: float
    timings: dict[str, float]
    needs_program: bool = False
    options: list[str] = []
    applies_to: list[str] = []
    needs_start: bool = False
    start_cutoff: str | None = None


class DocumentOut(BaseModel):
    id: str
    title: str
    program: str | None
    doc_type: str | None
    num_pages: int
    num_chunks: int
    source_url: str | None
