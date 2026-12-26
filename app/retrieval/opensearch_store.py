"""Thin wrapper around OpenSearch: create the index, write chunks, run BM25 and kNN queries."""

import logging
from typing import Any

from opensearchpy import OpenSearch, helpers

from app.retrieval.index_config import build_index_body

logger = logging.getLogger(__name__)

# Which fields each BM25 variant searches. These are the variants compared in the evaluation.
BM25_FIELDS = {
    "std": ["text.std"],
    "de": ["text"],
    "de_ngram": ["text", "text.ngram^0.3"],
}


def _filters(program: str | None, doc_ids: list[str] | None) -> list[dict]:
    clauses: list[dict] = []
    if program:
        clauses.append({"term": {"program": program}})
    if doc_ids:
        clauses.append({"terms": {"doc_id": doc_ids}})
    return clauses


class OpenSearchStore:
    def __init__(self, url: str, index: str, embedding_dim: int):
        self.client = OpenSearch(hosts=[url], timeout=30)
        self.index = index
        self.embedding_dim = embedding_dim

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def ensure_index(self, recreate: bool = False) -> None:
        exists = self.client.indices.exists(index=self.index)
        if exists and recreate:
            self.client.indices.delete(index=self.index)
            exists = False
        if not exists:
            self.client.indices.create(index=self.index, body=build_index_body(self.embedding_dim))
            logger.info("created index %s", self.index)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete_by_query(
            index=self.index, body={"query": {"term": {"doc_id": doc_id}}}, refresh=True, conflicts="proceed"
        )

    def index_chunks(self, docs: list[dict[str, Any]]) -> None:
        actions = ({"_index": self.index, "_id": d["chunk_id"], "_source": d} for d in docs)
        helpers.bulk(self.client, actions, refresh=True)

    def _search(self, body: dict) -> list[dict]:
        body["_source"] = {"excludes": ["embedding"]}
        res = self.client.search(index=self.index, body=body)
        return [{**hit["_source"], "score": hit["_score"] or 0.0} for hit in res["hits"]["hits"]]

    def bm25(
        self,
        query: str,
        size: int,
        variant: str = "de",
        program: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict]:
        fields = BM25_FIELDS[variant]
        match = {"multi_match": {"query": query, "fields": fields, "type": "most_fields"}}
        body = {"size": size, "query": {"bool": {"must": [match], "filter": _filters(program, doc_ids)}}}
        return self._search(body)

    def knn(
        self,
        vector: list[float],
        size: int,
        program: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict]:
        knn: dict[str, Any] = {"vector": vector, "k": size}
        filters = _filters(program, doc_ids)
        if filters:
            knn["filter"] = {"bool": {"filter": filters}}  # lucene engine filters during the HNSW search
        body = {"size": size, "query": {"knn": {"embedding": knn}}}
        return self._search(body)

    def section_chunks(self, section_id: str) -> list[dict]:
        """The same § from every document, in reading order."""
        body = {"size": 500, "query": {"term": {"section_id": section_id}}, "sort": ["doc_id", "chunk_index"]}
        return self._search(body)

    def transition_chunks(self, program: str) -> list[dict]:
        """The "Übergangsbestimmungen" of one program: they say from which start date the rules apply."""
        body = {
            "size": 10,
            "query": {
                "bool": {
                    "must": [{"match": {"section_title": "Übergangsbestimmungen Übergangsregelungen transitional"}}],
                    "filter": [{"term": {"program": program}}],
                }
            },
        }
        return self._search(body)

    def programs(self) -> list[str]:
        body = {"size": 0, "aggs": {"programs": {"terms": {"field": "program", "size": 200}}}}
        res = self.client.search(index=self.index, body=body)
        return sorted(b["key"] for b in res["aggregations"]["programs"]["buckets"])

    def count(self) -> int:
        if not self.client.indices.exists(index=self.index):
            return 0
        return int(self.client.count(index=self.index)["count"])
