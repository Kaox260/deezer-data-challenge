"""Shared retrieval building blocks, imported by both the Kaggle and Colab
notebooks so they score candidates the same tested way instead of duplicating
logic. Every model exposes .recommend(seed_tracks, title, k) -> list[track_id].

Scale note: the real dataset is ~1M train playlists x ~8.25M distinct tracks
(avg 67 tracks/playlist). A naive nested-loop co-occurrence count or a dense
embedding matrix over the full catalog do not fit in time/memory, so:
  - Model A uses implicit's ALS (sparse matrix factorization -- scales to
    millions of items via low-rank factors, CPU-friendly).
  - Model B uses a FAISS IVF-PQ index (compressed, scales to millions of
    vectors in a few hundred MB instead of tens of GB).
"""
from __future__ import annotations

import glob as glob_mod
import json

import duckdb
import numpy as np
import scipy.sparse as sp

from src.data import POPULARITY_COL, SONG_ID_COL, TRACKS_COL, dequantize, fetch_embeddings_for_ids

# implicit and faiss are imported lazily inside ALSModel/FaissEmbeddingModel:
# the Kaggle notebook only installs implicit, the Colab notebook only installs
# faiss, and this module is imported by both -- a top-level import of either
# would break the other notebook even when it never uses that class.


class PopularityModel:
    """Fallback used by every other model to backfill to k candidates, and the
    whole strategy for title-only playlists where there's no seed signal.

    popularity_rank is ASCENDING-bad: higher value = more popular (confirmed
    against real playlist-appearance frequency, not assumed from the name)."""

    def __init__(self) -> None:
        self.ranked: list[str] = []

    def fit(self, tracks_df, id_col: str = SONG_ID_COL, popularity_col: str = POPULARITY_COL):
        ordered = tracks_df.sort_values(popularity_col, ascending=False)
        self.ranked = ordered[id_col].tolist()
        return self

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        # Break out as soon as we have k -- a full list comprehension over
        # self.ranked (up to ~8.3M tracks) before slicing would scan the
        # entire catalog on every call instead of stopping early.
        exclude = set(seed_tracks)
        recs = []
        for track_id in self.ranked:
            if track_id not in exclude:
                recs.append(track_id)
                if len(recs) >= k:
                    break
        return recs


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


def _backfill_scored_append(
    ranked: list[tuple[str, float]], exclude: set[str], popularity: PopularityModel, k: int
) -> list[tuple[str, float]]:
    """Scored variant of _backfill: pads a (track_id, score) list with
    popularity tracks below every real score in `ranked`, so a reranker
    feature built from this score can still distinguish a genuine model match
    from a popularity-only backfill."""
    if len(ranked) >= k:
        return ranked[:k]
    floor = (min(s for _t, s in ranked) - 1.0) if ranked else 0.0
    seen = {t for t, _s in ranked} | exclude
    out = list(ranked)
    for track_id in popularity.ranked:
        if track_id not in seen:
            out.append((track_id, floor))
            seen.add(track_id)
            if len(out) >= k:
                break
    return out[:k]


def _backfill_scored(exclude: set[str], popularity: PopularityModel, k: int) -> list[tuple[str, float]]:
    """Pure popularity fallback (no model signal at all), scored by negative
    rank so order is preserved and the score still orders consistently with
    the scored lists above (higher = better)."""
    recs = popularity.recommend(list(exclude), None, k)
    return [(track_id, -float(i)) for i, track_id in enumerate(recs)]


class _ImplicitMFModel:
    """Shared fit/recommend logic for implicit's matrix-factorization
    algorithms (ALS, BPR): both subclass MatrixFactorizationBase and expose
    the same .fit(user_items) / .recommend(...) -> (ids, scores) interface,
    so only the algorithm object itself (self.model, set by the subclass
    __init__) differs between ALSModel and BPRModel."""

    model: object

    def __init__(self) -> None:
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.popularity = PopularityModel()

    def fit(self, playlists_df, tracks_df):
        self.popularity.fit(tracks_df)

        item_to_idx: dict[str, int] = {}
        idx_to_item: list[str] = []
        rows: list[int] = []
        cols: list[int] = []
        for playlist_row, tracks in enumerate(playlists_df[TRACKS_COL]):
            for track_id in tracks:
                col = item_to_idx.get(track_id)
                if col is None:
                    col = len(idx_to_item)
                    item_to_idx[track_id] = col
                    idx_to_item.append(track_id)
                rows.append(playlist_row)
                cols.append(col)

        self.item_to_idx = item_to_idx
        self.idx_to_item = idx_to_item
        data = np.ones(len(rows), dtype=np.float32)
        user_items = sp.csr_matrix((data, (rows, cols)), shape=(len(playlists_df), len(idx_to_item)))
        self.model.fit(user_items)
        return self

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        return [track_id for track_id, _score in self.recommend_scored(seed_tracks, title, k)]

    def recommend_scored(
        self, seed_tracks: list[str], title: str | None = None, k: int = 50
    ) -> list[tuple[str, float]]:
        """Scores every item by the dot product between a pseudo-user vector
        (the mean of the seed tracks' own learned item factors -- same
        centroid trick FaissEmbeddingModel uses for audio/collaborative
        embeddings) and every item's factor, computed directly instead of
        through implicit's own .recommend(..., recalculate_user=True).
        recalculate_user needs a closed-form per-model solve that ALS has but
        BPR's SGD-trained model does not (NotImplementedError:
        "recalculate_user is not supported with this model", confirmed
        against the real Kaggle run) -- this path works identically for both,
        since item_factors is a base attribute of every implicit matrix-
        factorization model (ALS and BPR alike)."""
        seed_cols = [self.item_to_idx[t] for t in seed_tracks if t in self.item_to_idx]
        if not seed_cols:
            return _backfill_scored(set(seed_tracks), self.popularity, k)

        item_factors = self.model.item_factors
        query = item_factors[seed_cols].mean(axis=0)
        scores = item_factors @ query

        exclude = set(seed_cols)
        n_fetch = min(len(scores), k + len(exclude) + 10)
        top_idx = np.argpartition(-scores, n_fetch - 1)[:n_fetch]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        ranked = [(self.idx_to_item[i], float(scores[i])) for i in top_idx if i not in exclude]
        return _backfill_scored_append(ranked, set(seed_tracks), self.popularity, k)


class ALSModel(_ImplicitMFModel):
    """Collaborative-filtering retrieval via implicit's ALS: minimizes a
    regularized squared reconstruction error over the user-item matrix
    (Koren, Bell & Volinsky, 2009). CPU-friendly, scales to the full
    ~8.3M-item catalog through low-rank factors instead of a dense/
    nested-loop co-occurrence."""

    def __init__(self, factors: int = 64, iterations: int = 15, regularization: float = 0.01) -> None:
        from implicit.als import AlternatingLeastSquares

        super().__init__()
        self.model = AlternatingLeastSquares(
            factors=factors, iterations=iterations, regularization=regularization
        )


class BPRModel(_ImplicitMFModel):
    """Collaborative-filtering retrieval via Bayesian Personalized Ranking
    (Rendle et al., 2009): optimizes a pairwise ranking loss directly
    (observed-item score > sampled-unobserved-item score) instead of ALS's
    pointwise reconstruction error. Matters here because the competition
    metric (NDCG@50/Recall@50) is itself rank-based, not rating-based -- BPR
    targets the same objective shape as the thing we're scored on, where ALS
    only approximates it as a side effect of reconstructing the matrix. Same
    CPU-friendly low-rank factors as ALS, same implicit-feedback input."""

    def __init__(self, factors: int = 64, iterations: int = 100, learning_rate: float = 0.01,
                 regularization: float = 0.01) -> None:
        from implicit.bpr import BayesianPersonalizedRanking

        super().__init__()
        self.model = BayesianPersonalizedRanking(
            factors=factors, iterations=iterations, learning_rate=learning_rate,
            regularization=regularization,
        )


class FaissEmbeddingModel:
    """Cosine-similarity retrieval over a single embedding source (audio OR
    collaborative -- pick one, see fit_from_parquet), indexed with FAISS
    IVF-PQ so the full ~8.3M-track catalog fits in a few hundred MB instead of
    tens of GB dense. Meant for the Colab notebook."""

    def __init__(self, dim: int, nlist: int = 2048, m: int = 64, nbits: int = 8) -> None:
        self.dim = dim
        self.nlist = nlist
        self.m = m
        self.nbits = nbits
        self.ids: list[str] = []
        self.index: faiss.Index | None = None
        self.popularity = PopularityModel()
        self._parquet_glob: str | None = None
        self._emb_col: str | None = None
        self._scale_col: str | None = None
        self._seed_vector_cache: dict[str, np.ndarray] = {}

    def fit_from_parquet(
        self,
        parquet_glob: str,
        emb_col: str,
        scale_col: str,
        tracks_df_for_popularity,
        id_col: str = SONG_ID_COL,
        train_sample_size: int = 200_000,
        batch_size: int = 50_000,
        max_vectors: int | None = None,
    ):
        import time

        import faiss
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        self.popularity.fit(tracks_df_for_popularity)
        self._parquet_glob = parquet_glob
        self._emb_col = emb_col
        self._scale_col = scale_col
        dim = self.dim

        files = sorted(glob_mod.glob(parquet_glob))
        if not files:
            raise FileNotFoundError(f"No files matched: {parquet_glob}")
        print(f"  found {len(files)} parquet file(s) matching {parquet_glob}")

        def _iter_normalized_batches():
            # Vectorized over pyarrow/numpy, not a per-row to_pylist() loop:
            # to_pylist() on a list<int8> column materializes every element as
            # a full Python int (huge overhead at 1024-dim x tens of thousands
            # of rows per batch) and was the actual cause of Colab OOM-killing
            # the kernel here, on top of being ~8x slower.
            for f in files:
                pf = pq.ParquetFile(f)
                for batch in pf.iter_batches(batch_size=batch_size, columns=[id_col, emb_col, scale_col]):
                    emb_arr = batch.column(emb_col)
                    scale_arr = batch.column(scale_col)
                    id_arr = batch.column(id_col)

                    valid_mask = pc.and_(
                        pc.fill_null(pc.equal(pc.list_value_length(emb_arr), dim), False),
                        pc.and_(pc.is_valid(scale_arr), pc.fill_null(pc.not_equal(scale_arr, 0), False)),
                    )
                    valid_idx = np.flatnonzero(np.asarray(valid_mask))
                    if len(valid_idx) == 0:
                        continue
                    valid_idx_arr = pa.array(valid_idx)

                    scale_valid = np.asarray(scale_arr.take(valid_idx_arr), dtype=np.float32)
                    ids_valid = id_arr.take(valid_idx_arr).to_pylist()
                    codes_np = np.asarray(emb_arr.take(valid_idx_arr).flatten(), dtype=np.int8).reshape(
                        len(valid_idx), dim
                    )

                    vecs = codes_np.astype(np.float32) * scale_valid[:, None]
                    norms = np.linalg.norm(vecs, axis=1)
                    nonzero = norms > 0
                    batch_vecs = (vecs[nonzero] / norms[nonzero, None]).astype(np.float32)
                    batch_ids = [ids_valid[i] for i in np.flatnonzero(nonzero)]
                    if len(batch_ids):
                        yield batch_ids, batch_vecs

        # Pass 1: collect a training sample for the IVF/PQ codebooks.
        t0 = time.time()
        train_vectors: list[np.ndarray] = []
        train_count = 0
        for _batch_ids, batch_mat in _iter_normalized_batches():
            train_vectors.append(batch_mat)
            train_count += len(batch_mat)
            print(f"  [1/2] train sample: {train_count}/{train_sample_size} vectors ({time.time() - t0:.0f}s)")
            if train_count >= train_sample_size:
                break
        train_matrix = np.vstack(train_vectors)[:train_sample_size]

        # verbose=True makes FAISS print its own k-means progress for the IVF
        # coarse quantizer -- training nlist clusters on CPU (no GPU) is the
        # single slowest step here and silent by default, which is what makes
        # a merely-slow run (can be 10-30+ min for nlist=4096 on a shared free
        # Colab CPU) indistinguishable from an actually-hung one.
        print(f"  [1/2] training IVFPQ (nlist={self.nlist}, m={self.m}) on {len(train_matrix)} vectors ...")
        t0 = time.time()
        quantizer = faiss.IndexFlatIP(self.dim)
        index = faiss.IndexIVFPQ(quantizer, self.dim, self.nlist, self.m, self.nbits, faiss.METRIC_INNER_PRODUCT)
        index.verbose = True
        quantizer.verbose = True
        index.train(train_matrix)
        print(f"  [1/2] trained in {time.time() - t0:.0f}s")

        # Pass 2: add every track to the trained index (capped at max_vectors
        # for a bounded quick-validation run -- None streams the full catalog,
        # which is what a real submission-grade run needs).
        print("  [2/2] adding tracks to the index"
              + (f" (capped at {max_vectors})" if max_vectors else "") + " ...")
        t0 = time.time()
        ids: list[str] = []
        for batch_ids, batch_mat in _iter_normalized_batches():
            if max_vectors is not None and len(ids) >= max_vectors:
                break
            if max_vectors is not None and len(ids) + len(batch_ids) > max_vectors:
                keep = max_vectors - len(ids)
                batch_ids, batch_mat = batch_ids[:keep], batch_mat[:keep]
            index.add(batch_mat)
            ids.extend(batch_ids)
            print(f"  [2/2] indexed {len(ids)} tracks ({time.time() - t0:.0f}s)")

        self.index = index
        self.ids = ids
        return self

    def save(self, index_path: str, ids_path: str) -> None:
        """Persists the built index to disk so a crashed/restarted kernel can
        reload it (near-instant) instead of re-running the minutes-long
        streaming build over the full catalog -- see `load`."""
        import faiss

        faiss.write_index(self.index, index_path)
        with open(ids_path, "w") as f:
            json.dump(self.ids, f)

    @classmethod
    def load(
        cls,
        index_path: str,
        ids_path: str,
        dim: int,
        parquet_glob: str,
        emb_col: str,
        scale_col: str,
        tracks_df_for_popularity,
        id_col: str = SONG_ID_COL,
        **kwargs,
    ) -> "FaissEmbeddingModel":
        """Reconstructs a model saved by `save` -- same post-fit state as
        fit_from_parquet (index, ids, popularity, seed-vector lookup config),
        without re-reading a single row of the embeddings parquet files."""
        import faiss

        self = cls(dim=dim, **kwargs)
        self.index = faiss.read_index(index_path)
        with open(ids_path) as f:
            self.ids = json.load(f)
        self.popularity.fit(tracks_df_for_popularity, id_col=id_col)
        self._parquet_glob = parquet_glob
        self._emb_col = emb_col
        self._scale_col = scale_col
        return self

    def prefetch_seed_vectors(self, seed_track_ids: list[str]) -> None:
        """Batch-fetches embeddings for a known set of seed tracks (e.g. every
        distinct track appearing as a seed across the test set) in one query,
        instead of one duckdb round-trip per recommend() call."""
        missing = [t for t in set(seed_track_ids) if t not in self._seed_vector_cache]
        if not missing:
            return
        fetched = fetch_embeddings_for_ids(self._parquet_glob, missing, self._emb_col, self._scale_col)
        self._seed_vector_cache.update(fetched)

    def recommend(self, seed_tracks: list[str], title: str | None = None, k: int = 50) -> list[str]:
        return [track_id for track_id, _score in self.recommend_scored(seed_tracks, title, k)]

    def recommend_scored(
        self, seed_tracks: list[str], title: str | None = None, k: int = 50
    ) -> list[tuple[str, float]]:
        """Same ranking as recommend(), paired with the cosine similarity
        (inner product over L2-normalized vectors) to the seed centroid --
        used as a reranker feature (src/reranker.py)."""
        missing = [t for t in seed_tracks if t not in self._seed_vector_cache]
        if missing:
            self.prefetch_seed_vectors(missing)

        vectors = [self._seed_vector_cache[t] for t in seed_tracks if t in self._seed_vector_cache]
        if not vectors:
            return _backfill_scored(set(seed_tracks), self.popularity, k)

        centroid = np.mean(vectors, axis=0).astype(np.float32)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        exclude = set(seed_tracks)
        # Over-fetch since some neighbors will be seed tracks themselves.
        distances, neighbor_idx = self.index.search(centroid.reshape(1, -1), k + len(exclude) + 10)
        ranked = [
            (self.ids[i], float(s))
            for i, s in zip(neighbor_idx[0], distances[0])
            if i != -1 and self.ids[i] not in exclude
        ]
        return _backfill_scored_append(ranked, exclude, self.popularity, k)
