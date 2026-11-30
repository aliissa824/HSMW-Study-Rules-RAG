"""Reciprocal Rank Fusion (Cormack et al., 2009).

Each retriever gives a ranked list. A document at rank r (1-based) gets weight / (k + r) from that list;
scores are summed across lists. Only ranks matter, so BM25 scores (0..30) and cosine scores (0..1)
never have to be put on the same scale.

Done in Python instead of an OpenSearch search pipeline, so it is easy to test, tune and explain.
"""


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("need one weight per ranked list")

    scores: dict[str, float] = {}
    for ranking, weight in zip(ranked_lists, weights, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    # sort by score, ties broken by id so results are reproducible
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
