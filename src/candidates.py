"""Shared retrieval building blocks, imported by both the Kaggle and Colab
notebooks so they score candidates the same tested way instead of duplicating
logic. Every model exposes .recommend(seed_tracks, title, k) -> list[track_id].
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from src.data import PLAYLIST_ID_COL, TRACKS_COL


class PopularityModel:
    """Fallback used by every other model to backfill to k candidates, and the
    whole strategy for title-only playlists where there's no seed signal."""

    def __init__(self) -> None:
        self.ranked: list[str] = []

    def fit(self, tracks_df, id_col: str = "song_id", popularity_col: str = "popularity_rank"):
        ordered = tracks_df.sort_values(popularity_col, ascending=True)
        self.ranked = ordered[id_col].tolist()
        return self

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        exclude = set(seed_tracks)
        return [t for t in self.ranked if t not in exclude][:k]


def _backfill(recs: list[str], exclude: set[str], popularity: PopularityModel, k: int) -> list[str]:
    if len(recs) >= k:
        return recs[:k]
    seen = set(recs) | exclude
    for track_id in popularity.ranked:
        if track_id not in seen:
            recs.append(track_id)
            seen.add(track_id)
            if len(recs) >= k:
                break
    return recs[:k]


class CoOccurrenceModel:
    """Item-item co-occurrence from train playlists. Cheap, CPU-only — meant for
    the Kaggle notebook."""

    def __init__(self) -> None:
        self.co: dict[str, Counter] = defaultdict(Counter)
        self.popularity = PopularityModel()

    def fit(self, playlists_df, tracks_df):
        self.popularity.fit(tracks_df)
        for tracks in playlists_df[TRACKS_COL]:
            if not tracks:
                continue
            for i, a in enumerate(tracks):
                for b in tracks[i + 1 :]:
                    self.co[a][b] += 1
                    self.co[b][a] += 1
        return self

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        if not seed_tracks:
            return self.popularity.recommend(seed_tracks, title, k)

        scores: Counter = Counter()
        for seed in seed_tracks:
            scores.update(self.co.get(seed, {}))
        for seed in seed_tracks:
            scores.pop(seed, None)

        ranked = [track_id for track_id, _ in scores.most_common()]
        return _backfill(ranked, set(seed_tracks), self.popularity, k)


class EmbeddingKNNModel:
    """Cosine similarity to the seed-track centroid in embedding space. Meant for
    the Colab notebook (GPU-friendly matmul over all tracks)."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.norms: np.ndarray = np.zeros(0, dtype=np.float32)
        self.index: dict[str, int] = {}
        self.popularity = PopularityModel()

    def fit(self, tracks_df, ids: list[str], matrix: np.ndarray):
        self.popularity.fit(tracks_df)
        self.ids = ids
        self.matrix = matrix
        self.index = {track_id: i for i, track_id in enumerate(ids)}
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        self.norms = norms
        return self

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        seed_rows = [self.index[t] for t in seed_tracks if t in self.index]
        if not seed_rows:
            return self.popularity.recommend(seed_tracks, title, k)

        centroid = self.matrix[seed_rows].mean(axis=0)
        centroid_norm = np.linalg.norm(centroid) or 1.0
        sims = (self.matrix @ centroid) / (self.norms * centroid_norm)

        order = np.argsort(-sims)
        exclude = set(seed_tracks)
        ranked = [self.ids[i] for i in order if self.ids[i] not in exclude]
        return _backfill(ranked, exclude, self.popularity, k)
