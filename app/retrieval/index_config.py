"""OpenSearch index for German chunks.

The chunk text is indexed three ways, so the evaluation can compare them:
  text        -> German analyzer: lowercase, German stop words, ä/ö/ü/ß normalization, light stemming
                 ("Prüfungen" and "Prüfung" match)
  text.std    -> standard analyzer, no German handling (the baseline most tutorials use)
  text.ngram  -> 4-character n-grams. German glues words together ("Wiederholungsprüfung"); n-grams let
                 a query for "Prüfung" still hit that compound word.
"""


def build_index_body(embedding_dim: int) -> dict:
    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "index.knn": True,
            "analysis": {
                "filter": {
                    "german_stop": {"type": "stop", "stopwords": "_german_"},
                    "german_stemmer": {"type": "stemmer", "language": "light_german"},
                },
                "tokenizer": {
                    "ngram_4": {"type": "ngram", "min_gram": 4, "max_gram": 4, "token_chars": ["letter", "digit"]}
                },
                "analyzer": {
                    "german_custom": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": ["lowercase", "german_stop", "german_normalization", "german_stemmer"],
                    },
                    "ngram_de": {
                        "type": "custom",
                        "tokenizer": "ngram_4",
                        "filter": ["lowercase", "german_normalization"],
                    },
                },
            },
        },
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "doc_title": {"type": "text", "analyzer": "german_custom", "fields": {"raw": {"type": "keyword"}}},
                "program": {"type": "keyword"},
                "doc_type": {"type": "keyword"},
                "source_url": {"type": "keyword", "index": False},
                "section_id": {"type": "keyword"},
                "section_title": {"type": "text", "analyzer": "german_custom"},
                "chunk_index": {"type": "integer"},
                "page_start": {"type": "integer"},
                "page_end": {"type": "integer"},
                "text": {
                    "type": "text",
                    "analyzer": "german_custom",
                    "fields": {
                        "std": {"type": "text", "analyzer": "standard"},
                        "ngram": {"type": "text", "analyzer": "ngram_de"},
                    },
                },
                "embedding": {
                    "type": "knn_vector",
                    "dimension": embedding_dim,
                    "method": {
                        "name": "hnsw",
                        "engine": "lucene",
                        "space_type": "cosinesimil",
                        "parameters": {"m": 16, "ef_construction": 256},
                    },
                },
            },
        },
    }
