"""Stage-2 learned reranker over merged candidate pools from every retriever
(ALS, BPR, FAISS, popularity) -- the retrieve-then-rerank pattern RAG
pipelines use (broad cheap retrieval, then a model that looks at
query-candidate interactions reorders the shortlist -- see IBM's writeups on
RAG retrieval metrics and the ColBERT late-interaction reranker) applied to
playlist completion instead of text search.

Only the challenge's own data feeds this: each retriever is fit on
playlists_train / tracks_metadata / embeddings-audio (official, optional per
the challenge page) -- no external dataset. The official `collaborative_
embedding` column in tracks_metadata is itself a legitimate FAISS source
(a second FaissEmbeddingModel instance, see notebooks/pipeline_kaggle.ipynb)
alongside the audio embeddings.

This replaces ensemble.py's winner-take-all "pick whichever whole model (A or
B) scored higher" with a single LightGBM LambdaMART ranker (Ke et al.;
objective directly targets NDCG, the competition's own metric) that sees
every retriever's opinion on every candidate as a feature row, and learns the
weighting from the REAL held-out NDCG@50/Recall@50 signal in src/eval.py
instead of a human-picked rule.

Usage shape (see notebooks/pipeline_kaggle.ipynb for the full run):
    pool = build_candidate_pool(seed_tracks, retrievers)
    feats = build_feature_matrix(pool, list(retrievers), popularity_lookup)
    # ... collect feats + labels across many ScenarioCases into one table ...
    booster = train_ranker(table, groups, feature_columns(list(retrievers)))
    ranked = rerank_playlist(seed_tracks, retrievers, booster, popularity_lookup, feature_columns(...))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 50
CANDIDATES_PER_SOURCE = 150


def feature_columns(retriever_names: list[str]) -> list[str]:
    cols = []
    for name in retriever_names:
        cols += [f"{name}_score", f"{name}_rank_recip", f"in_{name}"]
    cols += ["n_sources", "popularity_rank"]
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


def build_feature_matrix(
    pool: dict[str, dict],
    retriever_names: list[str],
    popularity_lookup: pd.Series,
) -> pd.DataFrame:
    """One row per pooled candidate: each retriever's score/rank/presence,
    source agreement count, and catalog popularity (tracks_metadata.
    popularity_rank, official data) -- same dense-features-always approach
    regardless of which sources actually proposed a given candidate, so every
    candidate produces the same feature shape."""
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
        rows.append(row)
    return pd.DataFrame(rows).set_index("track_id")


def build_training_table(
    cases: list,  # list[src.scenarios.ScenarioCase]
    retrievers: dict[str, object],
    popularity_lookup: pd.Series,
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
        feats = build_feature_matrix(pool, retriever_names, popularity_lookup)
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
    valid_table: pd.DataFrame | None = None,
    valid_groups: np.ndarray | None = None,
    early_stopping_rounds: int | None = None,
):
    """LambdaMART ranker (Ke et al., LightGBM) optimizing NDCG directly --
    the same metric src/eval.py scores the competition on, unlike ALS/BPR's
    own training objectives which only approximate ranking quality as a
    side effect.

    table/groups MUST be a different set of ScenarioCases than whatever is
    used afterwards to report the reranked score (see notebooks/
    pipeline_kaggle.ipynb's train/holdout split) -- evaluating on the same
    cases the ranker trained on overstates quality more the harder it's
    trained (num_boost_round, more rounds = more memorization of those exact
    cases), not genuine held-out generalization.

    valid_table/valid_groups (optional, same shape contract as table/groups
    but built from a THIRD set of cases, or at minimum the holdout set) let
    LightGBM's own early stopping pick num_boost_round instead of a fixed
    guess -- raising num_boost_round then costs more compute, never more
    overfitting, since training stops as soon as the validation NDCG stops
    improving."""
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
    feats = build_feature_matrix(pool, retriever_names, popularity_lookup)
    scores = booster.predict(feats[feature_cols])
    order = np.argsort(-scores)
    return feats.index[order][:k].tolist()
