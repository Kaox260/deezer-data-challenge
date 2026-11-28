"""Item-item co-occurrence model with position-decay weighting -- the
fwd/sym/fwdonly family from the handoff (sources that scored 0.164/0.161/
0.158 alone there). Built as a sparse item-item matrix from the official
playlists_train data only.

Two uses:
  1. As a retriever: recommend_scored(seed_tracks, ...) sums each seed
     track's co-occurring-item weights, returns the top-k -- a candidate
     source like any other in src/candidates.py, pluggable straight into
     the existing build_candidate_pool machinery.
  2. As a FEATURE source: pairwise_features(seed_tracks, candidate_ids)
     returns per-candidate co-occurrence statistics against the seed set
     (the handoff's "cooc" block, 17 features there; a focused subset
     here) -- the closest CPU-feasible analogue to the neural
     cross-encoder's per-pair cross-attention: instead of learning
     seed<->candidate interactions end to end, we engineer them directly
     from co-occurrence counts and hand them to the GBM reranker.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.data import TRACKS_COL


class CooccurrenceModel:
    def __init__(self, window: int = 5, decay: float = 0.3, symmetric: bool = True):
        """window: max track-position distance within a playlist counted as
        co-occurring (keeps the pair count per playlist linear in `window`
        instead of quadratic in playlist length -- required to fit the full
        ~1M-playlist dataset in memory/time; see fit()'s docstring for the
        scale this was designed against).
        decay: per-position-distance weight = exp(-decay * (dist - 1)), so
        adjacent tracks (dist=1) always weigh 1.0 and weight falls off with
        distance -- "distance decay" in the handoff. decay=0 disables it
        (flat weight regardless of distance within the window).
        symmetric: count both directions (A near B counts for both A->B and
        B->A, matching "sym") vs forward-only (A before B only, "fwdonly")."""
        self.window = window
        self.decay = decay
        self.symmetric = symmetric
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.matrix: sp.csr_matrix | None = None  # item x item, weight = co-occurrence strength

    def fit(self, playlists_df) -> "CooccurrenceModel":
        """O(total_tracks) to build the item vocabulary (same cost ALSModel/
        BPRModel already pay at this scale), then O(total_tracks * window)
        vectorized (numpy slicing per distance offset, not a nested Python
        loop per pair) for the co-occurrence pairs themselves. Still
        produces tens to hundreds of millions of (row, col, weight) entries
        at the full ~1M-playlist scale -- cap playlists_df first (same
        MAX_PLAYLISTS pattern as notebooks/pipeline_kaggle.ipynb) if this is
        too slow/memory-heavy to start with, then scale up once confirmed
        working."""
        item_to_idx: dict[str, int] = {}
        idx_to_item: list[str] = []
        row_chunks: list[np.ndarray] = []
        col_chunks: list[np.ndarray] = []
        weight_chunks: list[np.ndarray] = []

        for tracks in playlists_df[TRACKS_COL]:
            n = len(tracks)
            if n < 2:
                continue
            idxs = np.empty(n, dtype=np.int32)
            for pos, track_id in enumerate(tracks):
                i = item_to_idx.get(track_id)
                if i is None:
                    i = len(idx_to_item)
                    item_to_idx[track_id] = i
                    idx_to_item.append(track_id)
                idxs[pos] = i

            max_d = min(self.window, n - 1)
            for d in range(1, max_d + 1):
                left, right = idxs[:-d], idxs[d:]
                w = 1.0 if self.decay <= 0 else float(np.exp(-self.decay * (d - 1)))
                weights = np.full(len(left), w, dtype=np.float32)
                row_chunks.append(left)
                col_chunks.append(right)
                weight_chunks.append(weights)
                if self.symmetric:
                    row_chunks.append(right)
                    col_chunks.append(left)
                    weight_chunks.append(weights)

        n_items = len(idx_to_item)
        rows = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int32)
        cols = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int32)
        weights = np.concatenate(weight_chunks) if weight_chunks else np.empty(0, dtype=np.float32)

        mat = sp.coo_matrix((weights, (rows, cols)), shape=(n_items, n_items)).tocsr()
        mat.sum_duplicates()  # repeated co-occurrences across playlists accumulate

        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        self.matrix = mat
        return self

    def recommend_scored(
        self, seed_tracks: list[str], title: str | None = None, k: int = 50
    ) -> list[tuple[str, float]]:
        seed_idx = [self.item_to_idx[t] for t in seed_tracks if t in self.item_to_idx]
        if not seed_idx or self.matrix is None:
            return []
        scores = np.asarray(self.matrix[seed_idx].sum(axis=0)).ravel()
        exclude = set(seed_idx)
        n_fetch = min(len(scores), k + len(exclude) + 10)
        if n_fetch == 0:
            return []
        top_idx = np.argpartition(-scores, n_fetch - 1)[:n_fetch]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [
            (self.idx_to_item[i], float(scores[i]))
            for i in top_idx
            if i not in exclude and scores[i] > 0
        ][:k]

    def pairwise_features(
        self, seed_tracks: list[str], candidate_ids: list[str]
    ) -> dict[str, dict[str, float]]:
        """Per-candidate co-occurrence stats against the seed set -- the GBM
        reranker's "cooc" feature block (src/reranker_v2.py)."""
        empty = {"cooc_max": 0.0, "cooc_mean": 0.0, "cooc_sum": 0.0, "cooc_nseeds": 0.0}
        seed_idx = [self.item_to_idx[t] for t in seed_tracks if t in self.item_to_idx]
        if not seed_idx or self.matrix is None:
            return {c: dict(empty) for c in candidate_ids}

        sub = self.matrix[seed_idx]  # (n_seeds, n_items), CSR row-sliced
        out: dict[str, dict[str, float]] = {}
        for c in candidate_ids:
            ci = self.item_to_idx.get(c)
            if ci is None:
                out[c] = dict(empty)
                continue
            col = np.asarray(sub[:, ci].todense()).ravel()
            out[c] = {
                "cooc_max": float(col.max()),
                "cooc_mean": float(col.mean()),
                "cooc_sum": float(col.sum()),
                "cooc_nseeds": float(np.count_nonzero(col)),
            }
        return out
