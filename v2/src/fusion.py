"""Reciprocal Rank Fusion (RRF): combines several ranked candidate lists
into one pool without needing comparable scores across sources -- a
co-occurrence weight and a FAISS cosine similarity live on different
scales, so summing raw scores across sources is not meaningful. RRF only
uses each source's RANK, which is always comparable:
    fused_score(item) = sum over sources containing item of 1 / (k + rank)

Matches the handoff's stage-1 candidate build: top-k from every source,
combined by RRF, truncated to a wider pool (600 there) than any single
retriever's own top-k -- handed to the reranker instead of a human picking
one source's list.
"""
from __future__ import annotations

DEFAULT_RRF_K = 60  # Cormack et al. (2009)'s standard constant


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[str, float]]], k: int = DEFAULT_RRF_K
) -> dict[str, float]:
    """ranked_lists: source_name -> list of (track_id, score), already
    sorted best-first (every retriever's recommend_scored returns this
    shape). Returns track_id -> fused RRF score (higher = better), over the
    union of every source's candidates."""
    fused: dict[str, float] = {}
    for _name, ranked in ranked_lists.items():
        for rank, (track_id, _score) in enumerate(ranked, start=1):
            fused[track_id] = fused.get(track_id, 0.0) + 1.0 / (k + rank)
    return fused


def fuse_candidate_pool(
    seed_tracks: list[str],
    retrievers: dict[str, object],
    k_per_source: int = 150,
    pool_size: int = 600,
    k_rrf: int = DEFAULT_RRF_K,
) -> list[str]:
    """Top k_per_source from every retriever, fused by RRF, truncated to
    pool_size candidates -- the candidate pool src/reranker_v2.py reranks."""
    ranked_lists = {
        name: model.recommend_scored(seed_tracks, None, k=k_per_source)
        for name, model in retrievers.items()
    }
    fused = reciprocal_rank_fusion(ranked_lists, k=k_rrf)
    ordered = sorted(fused.items(), key=lambda kv: -kv[1])
    return [track_id for track_id, _score in ordered[:pool_size]]
