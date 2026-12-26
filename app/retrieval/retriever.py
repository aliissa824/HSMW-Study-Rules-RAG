"""One entry point for every retrieval mode, so the API and the evaluation use exactly the same code."""

from dataclasses import dataclass, field
from typing import Protocol

from app.retrieval.fusion import reciprocal_rank_fusion

# mode name -> (BM25 variant or None, use dense?)
MODES: dict[str, tuple[str | None, bool]] = {
    "bm25_std": ("std", False),
    "bm25_de": ("de", False),
    "bm25_de_ngram": ("de_ngram", False),
    "dense": (None, True),
    "hybrid": ("de", True),
    "hybrid_ngram": ("de_ngram", True),
    "hybrid_50": ("de", True),
    "hybrid_25": ("de", True),
    "hybrid_10": ("de", True),
}
# How much BM25 counts compared to vector search. Modes not listed here: both count the same (1.0)
BM25_WEIGHT = {"hybrid_50": 0.5, "hybrid_25": 0.25, "hybrid_10": 0.1}


class SearchStore(Protocol):
    def bm25(self, query: str, size: int, variant: str = "de", program=None, doc_ids=None) -> list[dict]: ...
    def knn(self, vector: list[float], size: int, program=None, doc_ids=None) -> list[dict]: ...


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_start: int
    page_end: int
    text: str
    source_url: str | None = None
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)  # rank in each sub-retriever, for debugging


def to_hit(d: dict) -> Hit:
    return Hit(
        chunk_id=d["chunk_id"],
        doc_id=d["doc_id"],
        doc_title=d.get("doc_title", ""),
        section_id=d.get("section_id", ""),
        section_title=d.get("section_title", ""),
        page_start=d.get("page_start", 0),
        page_end=d.get("page_end", 0),
        text=d.get("text", ""),
        source_url=d.get("source_url"),
        score=float(d.get("score", 0.0)),
    )


class Retriever:
    def __init__(self, store: SearchStore, embedder: QueryEmbedder, rrf_k: int = 60, candidate_multiplier: int = 4):
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        program: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}', choose one of {sorted(MODES)}")
        bm25_variant, use_dense = MODES[mode]
        is_hybrid = bm25_variant is not None and use_dense
        depth = max(top_k * self.candidate_multiplier, 20) if is_hybrid else top_k

        lists: dict[str, list[dict]] = {}
        if bm25_variant is not None:
            lists["bm25"] = self.store.bm25(query, depth, bm25_variant, program, doc_ids)
        if use_dense:
            vector = self.embedder.embed_query(query)
            lists["dense"] = self.store.knn(vector, depth, program, doc_ids)

        if not is_hybrid:
            (results,) = lists.values()
            hits = [to_hit(d) for d in results[:top_k]]
            for rank, h in enumerate(hits, start=1):
                h.ranks[next(iter(lists))] = rank
            return hits

        by_id: dict[str, dict] = {}
        rank_info: dict[str, dict[str, int]] = {}
        for name, results in lists.items():
            for rank, d in enumerate(results, start=1):
                by_id.setdefault(d["chunk_id"], d)
                rank_info.setdefault(d["chunk_id"], {})[name] = rank

        weights = [BM25_WEIGHT.get(mode, 1.0), 1.0]  # same order as in "lists": bm25, dense
        fused = reciprocal_rank_fusion([[d["chunk_id"] for d in r] for r in lists.values()], self.rrf_k, weights)
        hits = []
        for chunk_id, score in fused[:top_k]:
            h = to_hit(by_id[chunk_id])
            h.score = score
            h.ranks = rank_info[chunk_id]
            hits.append(h)
        return hits
