"""Stage-2 learned reranker over an RRF-fused candidate pool
(src/fusion.py) -- the same retrieve-then-rerank idea as the v1 project's
src/reranker.py, extended with the handoff's richer per-pair features:
  - `cooc`: pairwise seed<->candidate co-occurrence statistics
    (src/cooccurrence.py) -- the closest CPU/GPU-cheap analogue to the
    neural cross-encoder's per-pair cross-attention.
  - artist/album overlap with the seed set (src/meta_continuation.py's
    vocabulary, official artist_id/album_id).
  - the fused RRF score itself as a feature, alongside each retriever's own
    score/rank -- lets the GBM learn how much to trust fusion vs. any one
    source, rather than picking one by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion

K = 50
CANDIDATES_PER_SOURCE = 150
POOL_SIZE = 600


def feature_columns(retriever_names: list[str]) -> list[str]:
    cols = []
    for name in retriever_names:
        cols += [f"{name}_score", f"{name}_rank_recip", f"in_{name}"]
    cols += [
        "n_sources", "rrf_score", "popularity_rank",
        "cooc_max", "cooc_mean", "cooc_sum", "cooc_nseeds",
        "artist_overlap", "album_overlap",
    ]
    return cols


def build_candidate_pool(
    seed_tracks: list[str],
    retrievers: dict[str, object],
    k_per_source: int = CANDIDATES_PER_SOURCE,
    pool_size: int = POOL_SIZE,
) -> dict[str, dict]:
    """Per-source score/rank bookkeeping like v1, but restricted to the
    RRF-fused top `pool_size` candidates (src/fusion.py) instead of the raw
    union of every source's top-k: a wider, better-recall net chosen by
    rank agreement across sources (the handoff measures 0.42 candidate
    recall at pool_size=600) rather than unioning everything blindly."""
    ranked_lists = {
        name: model.recommend_scored(seed_tracks, None, k=k_per_source)
        for name, model in retrievers.items()
    }
    fused = reciprocal_rank_fusion(ranked_lists, k=DEFAULT_RRF_K)
    kept = {tid for tid, _s in sorted(fused.items(), key=lambda kv: -kv[1])[:pool_size]}

    pool: dict[str, dict] = {}
    for name, ranked in ranked_lists.items():
        for rank, (track_id, score) in enumerate(ranked):
            if track_id not in kept:
                continue
            entry = pool.setdefault(track_id, {})
            entry[f"{name}_score"] = float(score)
            entry[f"{name}_rank_recip"] = 1.0 / (rank + 1)
            entry[f"in_{name}"] = 1
    for track_id, entry in pool.items():
        entry["n_sources"] = sum(entry.get(f"in_{name}", 0) for name in retrievers)
        entry["rrf_score"] = fused.get(track_id, 0.0)
    return pool


def build_feature_matrix(
    pool: dict[str, dict],
    retriever_names: list[str],
    popularity_lookup: pd.Series,
    cooccurrence_model,
    artist_album_model,
    seed_tracks: list[str],
) -> pd.DataFrame:
    default_popularity = float(popularity_lookup.max()) if len(popularity_lookup) else 0.0
    candidate_ids = list(pool.keys())
    empty_cooc = {"cooc_max": 0.0, "cooc_mean": 0.0, "cooc_sum": 0.0, "cooc_nseeds": 0.0}
    cooc_feats = (
        cooccurrence_model.pairwise_features(seed_tracks, candidate_ids)
        if cooccurrence_model is not None and candidate_ids
        else {}
    )

    seed_artists: set = set()
    seed_albums: set = set()
    if artist_album_model is not None:
        seed_artists = {artist_album_model.song_to_artist.get(t) for t in seed_tracks} - {None}
        seed_albums = {artist_album_model.song_to_album.get(t) for t in seed_tracks} - {None}

    rows = []
    for track_id, entry in pool.items():
        row: dict = {"track_id": track_id}
        for name in retriever_names:
            row[f"{name}_score"] = entry.get(f"{name}_score", 0.0)
            row[f"{name}_rank_recip"] = entry.get(f"{name}_rank_recip", 0.0)
            row[f"in_{name}"] = entry.get(f"in_{name}", 0)
        row["n_sources"] = entry.get("n_sources", 0)
        row["rrf_score"] = entry.get("rrf_score", 0.0)
        row["popularity_rank"] = float(popularity_lookup.get(track_id, default_popularity))
        row.update(cooc_feats.get(track_id, empty_cooc))

        if artist_album_model is not None:
            cand_artist = artist_album_model.song_to_artist.get(track_id)
            cand_album = artist_album_model.song_to_album.get(track_id)
            row["artist_overlap"] = int(cand_artist is not None and cand_artist in seed_artists)
            row["album_overlap"] = int(cand_album is not None and cand_album in seed_albums)
        else:
            row["artist_overlap"] = 0
            row["album_overlap"] = 0
        rows.append(row)
    return pd.DataFrame(rows).set_index("track_id")


def build_training_table(
    cases: list,  # list[src.scenarios.ScenarioCase]
    retrievers: dict[str, object],
    popularity_lookup: pd.Series,
    cooccurrence_model,
    artist_album_model,
    k_per_source: int = CANDIDATES_PER_SOURCE,
    pool_size: int = POOL_SIZE,
) -> tuple[pd.DataFrame, np.ndarray]:
    retriever_names = list(retrievers.keys())
    frames, groups = [], []
    for case in cases:
        pool = build_candidate_pool(case.seed_tracks, retrievers, k_per_source, pool_size)
        if not pool:
            continue
        feats = build_feature_matrix(
            pool, retriever_names, popularity_lookup, cooccurrence_model,
            artist_album_model, case.seed_tracks,
        )
        feats["label"] = [int(t in case.truth) for t in feats.index]
        feats["playlist_id"] = case.playlist_id
        feats["scenario"] = case.scenario
        frames.append(feats)
        groups.append(len(feats))
    table = pd.concat(frames) if frames else pd.DataFrame()
    return table, np.array(groups, dtype=int)


DEFAULT_LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [50],
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "verbose": -1,
}


def train_ranker(
    table: pd.DataFrame,
    groups: np.ndarray,
    feature_cols: list[str],
    params: dict | None = None,
    num_boost_round: int = 1000,
    valid_table: pd.DataFrame | None = None,
    valid_groups: np.ndarray | None = None,
    early_stopping_rounds: int | None = 30,
):
    """Same train/holdout + early-stopping discipline as the v1 project
    learned the hard way: table/groups must be a DIFFERENT set of cases
    than whatever later reports the score, else raising num_boost_round
    just memorizes the eval set instead of generalizing."""
    import lightgbm as lgb

    dataset = lgb.Dataset(table[feature_cols], label=table["label"].to_numpy(), group=groups)
    merged_params = {**DEFAULT_LGB_PARAMS, **(params or {})}

    callbacks = []
    valid_sets = None
    if valid_table is not None and valid_groups is not None:
        valid_set = lgb.Dataset(
            valid_table[feature_cols], label=valid_table["label"].to_numpy(),
            group=valid_groups, reference=dataset,
        )
        valid_sets = [valid_set]
        if early_stopping_rounds:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    return lgb.train(
        merged_params, dataset, num_boost_round=num_boost_round,
        valid_sets=valid_sets, callbacks=callbacks or None,
    )


def rerank_playlist(
    seed_tracks: list[str],
    retrievers: dict[str, object],
    booster,
    popularity_lookup: pd.Series,
    cooccurrence_model,
    artist_album_model,
    feature_cols: list[str],
    k: int = K,
    k_per_source: int = CANDIDATES_PER_SOURCE,
    pool_size: int = POOL_SIZE,
) -> list[str]:
    retriever_names = list(retrievers.keys())
    pool = build_candidate_pool(seed_tracks, retrievers, k_per_source, pool_size)
    if not pool:
        return []
    feats = build_feature_matrix(
        pool, retriever_names, popularity_lookup, cooccurrence_model,
        artist_album_model, seed_tracks,
    )
    scores = booster.predict(feats[feature_cols])
    order = np.argsort(-scores)
    return feats.index[order][:k].tolist()
