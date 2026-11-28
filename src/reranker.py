"""Stage-2 learned reranker over merged candidate pools from every retriever
(ALS, BPR, FAISS, popularity) -- the retrieve-then-rerank pattern RAG
pipelines use (broad cheap retrieval, then a model that looks at
query-candidate interactions reorders the shortlist -- see IBM's writeups on
RAG retrieval metrics and the ColBERT late-interaction reranker) applied to
playlist completion instead of text search.

This replaces ensemble.py's winner-take-all "pick whichever whole model (A or
B) scored higher" with a single LightGBM LambdaMART ranker (Ke et al.;
objective directly targets NDCG, the competition's own metric) that sees
every retriever's opinion on every candidate as a feature row, and learns the
weighting from the REAL held-out NDCG@50/Recall@50 signal in src/eval.py
instead of a human-picked rule.

Usage shape (see notebooks/pipeline_kaggle.ipynb for the full run):
    pool = build_candidate_pool(seed_tracks, retrievers)
    feats = build_feature_matrix(pool, list(retrievers), popularity_lookup, enrichment, seed_tracks)
    # ... collect feats + labels across many ScenarioCases into one table ...
    booster = train_ranker(table, groups, feature_columns(list(retrievers)))
    ranked = rerank_playlist(seed_tracks, retrievers, booster, popularity_lookup, enrichment, feature_columns(...))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.spotify_enrich import GENRE_COL
from src.spotify_enrich import NUMERIC_FEATURE_COLS as SPOTIFY_NUMERIC_COLS

K = 50
CANDIDATES_PER_SOURCE = 150


def feature_columns(retriever_names: list[str]) -> list[str]:
    cols = []
    for name in retriever_names:
        cols += [f"{name}_score", f"{name}_rank_recip", f"in_{name}"]
    cols += ["n_sources", "popularity_rank", "spotify_sim", "spotify_available", "genre_match"]
    return cols


def build_candidate_pool(
    seed_tracks: list[str],
    retrievers: dict[str, object],
    k_per_source: int = CANDIDATES_PER_SOURCE,
) -> dict[str, dict]:
    """Unions each retriever's top k_per_source scored candidates (model
    .recommend_scored(seed_tracks, None, k) -- see src/candidates.py) into one
    pool keyed by track_id, carrying every source's score/rank as separate
    features so the ranker can learn which source to trust per situation
    instead of a human picking a single winner."""
    pool: dict[str, dict] = {}
    for name, model in retrievers.items():
        scored = model.recommend_scored(seed_tracks, None, k=k_per_source)
        for rank, (track_id, score) in enumerate(scored):
            entry = pool.setdefault(track_id, {})
            entry[f"{name}_score"] = float(score)
            entry[f"{name}_rank_recip"] = 1.0 / (rank + 1)
            entry[f"in_{name}"] = 1
    for entry in pool.values():
        entry["n_sources"] = sum(entry.get(f"in_{name}", 0) for name in retrievers)
    return pool


def _seed_spotify_profile(
    seed_tracks: list[str], enrichment: pd.DataFrame
) -> tuple[np.ndarray | None, set]:
    """Mean numeric mood/popularity vector + top-3 genres over whichever seed
    tracks matched the Spotify enrichment table (src/spotify_enrich.py).
    None/empty when no seed track matched -- most playlists, since the
    enrichment table only covers the ~10k most popular Spotify tracks."""
    matched_ids = [t for t in seed_tracks if t in enrichment.index]
    if not matched_ids:
        return None, set()
    sub = enrichment.loc[matched_ids]
    vec = sub[SPOTIFY_NUMERIC_COLS].mean().to_numpy(dtype=float)
    genres = set(sub[GENRE_COL].value_counts().head(3).index)
    return vec, genres


def build_feature_matrix(
    pool: dict[str, dict],
    retriever_names: list[str],
    popularity_lookup: pd.Series,
    enrichment: pd.DataFrame,
    seed_tracks: list[str],
) -> pd.DataFrame:
    """One row per pooled candidate: each retriever's score/rank/presence,
    source agreement count, catalog popularity, and a Spotify mood/genre
    similarity to the seed tracks (0/flagged when unavailable, same
    dense-features-always approach as judge_classifier.py's aggregate_track_
    features, so every candidate produces the same feature shape)."""
    seed_vec, seed_genres = _seed_spotify_profile(seed_tracks, enrichment)
    default_popularity = float(popularity_lookup.max()) if len(popularity_lookup) else 0.0

    rows = []
    for track_id, entry in pool.items():
        row: dict = {"track_id": track_id}
        for name in retriever_names:
            row[f"{name}_score"] = entry.get(f"{name}_score", 0.0)
            row[f"{name}_rank_recip"] = entry.get(f"{name}_rank_recip", 0.0)
            row[f"in_{name}"] = entry.get(f"in_{name}", 0)
        row["n_sources"] = entry.get("n_sources", 0)
        row["popularity_rank"] = float(popularity_lookup.get(track_id, default_popularity))

        if seed_vec is not None and track_id in enrichment.index:
            cand = enrichment.loc[track_id]
            cand_vec = cand[SPOTIFY_NUMERIC_COLS].to_numpy(dtype=float)
            row["spotify_sim"] = -float(np.linalg.norm(cand_vec - seed_vec))
            row["spotify_available"] = 1
            row["genre_match"] = int(cand[GENRE_COL] in seed_genres)
        else:
            row["spotify_sim"] = 0.0
            row["spotify_available"] = 0
            row["genre_match"] = 0
        rows.append(row)
    return pd.DataFrame(rows).set_index("track_id")


def build_training_table(
    cases: list,  # list[src.scenarios.ScenarioCase]
    retrievers: dict[str, object],
    popularity_lookup: pd.Series,
    enrichment: pd.DataFrame,
    k_per_source: int = CANDIDATES_PER_SOURCE,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Builds the LightGBM training table: one row per (case, candidate),
    binary label = "is this candidate actually in the held-out truth",
    contiguous per case so the returned group-size array lines up with
    lgb.Dataset(..., group=groups) -- LambdaRank needs to know where one
    query's candidates end and the next one's begin."""
    retriever_names = list(retrievers.keys())
    frames = []
    groups = []
    for case in cases:
        pool = build_candidate_pool(case.seed_tracks, retrievers, k_per_source)
        if not pool:
            continue
        feats = build_feature_matrix(pool, retriever_names, popularity_lookup, enrichment, case.seed_tracks)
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
    num_boost_round: int = 200,
):
    """LambdaMART ranker (Ke et al., LightGBM) optimizing NDCG directly --
    the same metric src/eval.py scores the competition on, unlike ALS/BPR's
    own training objectives which only approximate ranking quality as a
    side effect."""
    import lightgbm as lgb

    dataset = lgb.Dataset(table[feature_cols], label=table["label"].to_numpy(), group=groups)
    merged_params = {**DEFAULT_LGB_PARAMS, **(params or {})}
    return lgb.train(merged_params, dataset, num_boost_round=num_boost_round)


def rerank_playlist(
    seed_tracks: list[str],
    retrievers: dict[str, object],
    booster,
    popularity_lookup: pd.Series,
    enrichment: pd.DataFrame,
    feature_cols: list[str],
    k: int = K,
    k_per_source: int = CANDIDATES_PER_SOURCE,
) -> list[str]:
    """Inference-time path: build the same candidate pool + features as
    training, score every candidate with the trained booster, return the
    top k track_ids."""
    retriever_names = list(retrievers.keys())
    pool = build_candidate_pool(seed_tracks, retrievers, k_per_source)
    if not pool:
        return []
    feats = build_feature_matrix(pool, retriever_names, popularity_lookup, enrichment, seed_tracks)
    scores = booster.predict(feats[feature_cols])
    order = np.argsort(-scores)
    return feats.index[order][:k].tolist()
