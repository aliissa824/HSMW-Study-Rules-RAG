"""Check the exact request bodies we send to OpenSearch (no server needed)."""

from unittest.mock import MagicMock

from app.retrieval.opensearch_store import OpenSearchStore


def _store() -> OpenSearchStore:
    store = OpenSearchStore("http://localhost:9200", "test-index", 4)
    store.client = MagicMock()
    store.client.search.return_value = {
        "hits": {"hits": [{"_score": 2.5, "_source": {"chunk_id": "d:0", "doc_id": "d", "text": "t"}}]}
    }
    return store


def test_bm25_body_uses_variant_fields_and_filters():
    store = _store()
    hits = store.bm25("Wiederholung", 10, variant="de_ngram", program="Mathe")
    body = store.client.search.call_args.kwargs["body"]
    match = body["query"]["bool"]["must"][0]["multi_match"]
    assert match["fields"] == ["text", "text.ngram^0.3"]
    assert body["query"]["bool"]["filter"] == [{"term": {"program": "Mathe"}}]
    assert body["_source"] == {"excludes": ["embedding"]}
    assert hits == [{"chunk_id": "d:0", "doc_id": "d", "text": "t", "score": 2.5}]


def test_knn_body_puts_filter_inside_knn_clause():
    store = _store()
    store.knn([0.1, 0.2, 0.3, 0.4], 5, doc_ids=["d"])
    knn = store.client.search.call_args.kwargs["body"]["query"]["knn"]["embedding"]
    assert knn["k"] == 5 and len(knn["vector"]) == 4
    assert knn["filter"] == {"bool": {"filter": [{"terms": {"doc_id": ["d"]}}]}}


def test_knn_without_filter_has_no_filter_key():
    store = _store()
    store.knn([0.0] * 4, 3)
    assert "filter" not in store.client.search.call_args.kwargs["body"]["query"]["knn"]["embedding"]
