"""Parquet loaders + embedding dequantization for the Deezer playlist challenge.

Column names/paths below were confirmed against the real downloaded dataset
(data/), not just the challenge page text -- notably:
  - the playlist title column is `title`, not `playlist_title`
  - popularity_rank is ASCENDING-bad / DESCENDING-good: higher value = more
    popular (confirmed by correlating rank against real playlist-appearance
    frequency). See src/candidates.py::PopularityModel.
  - train/test each have a separate "-controls-v1.parquet" file (provenance
    control playlists, scoring-optional) alongside the main partitions --
    excluded from the default loaders below, available via the *_controls
    functions if ever needed.
"""
from __future__ import annotations

import glob

import duckdb
import numpy as np
import pandas as pd

PLAYLIST_ID_COL = "playlist_id"
TITLE_COL = "title"
TRACKS_COL = "tracks"

SONG_ID_COL = "song_id"
SONG_TITLE_COL = "song_title"
ARTIST_COL = "artist_name"
ARTIST_ID_COL = "artist_id"
ALBUM_ID_COL = "album_id"
ALBUM_TITLE_COL = "album_title"
LYRICS_ID_COL = "lyrics_id"
LYRICS_EXTRACT_COL = "lyrics_extract"
POPULARITY_COL = "popularity_rank"
COLLAB_EMB_COL = "collaborative_embedding"
COLLAB_SCALE_COL = "collaborative_embedding_scale"
AUDIO_EMB_COL = "audio_embedding"
AUDIO_SCALE_COL = "audio_embedding_scale"

# Full tracks_metadata schema (confirmed against the real parquet files):
# song_id, album_id, artist_id, album_title, artist_name, song_title,
# lyrics_id, popularity_rank, collaborative_embedding(+_scale),
# lyrics_extract. album_id/artist_id/lyrics_id are official data the v1
# project never used: lyrics_id in particular groups different RECORDINGS
# of the same song (8.3M tracks collapse to ~5.5M distinct songs by
# artist+title+lyrics_id) -- useful for deduping near-identical candidates
# and for a title_only/lyrics-based retrieval signal (lyrics_extract).


def _read_glob(pattern: str, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return pd.concat((pd.read_parquet(f, columns=columns) for f in files), ignore_index=True)


def load_playlists_train(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/train/playlists_train-part-*.parquet")


def load_playlists_train_controls(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/train/playlists_train-controls-v1.parquet")


def load_playlists_test(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/test-input/playlists_test_input-000000000000.parquet")


def load_playlists_test_controls(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/test-input/playlists_test_input-controls-v1.parquet")


def load_tracks_metadata(data_dir: str = "data", columns: list[str] | None = None) -> pd.DataFrame:
    # columns=None (default) loads every column, including the two heaviest --
    # collaborative_embedding and lyrics_extract -- at ~355MB/1.4M rows combined
    # (measured on the real dataset). Callers that only need e.g. popularity
    # ranking should pass columns=[SONG_ID_COL, POPULARITY_COL] to skip that
    # parquet column-pushdown entirely instead of loading then dropping it.
    return _read_glob(f"{data_dir}/tracks/tracks_metadata-part-*.parquet", columns=columns)


def load_audio_embeddings(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/embeddings-audio/tracks_audio_embeddings-part-*.parquet")


def dequantize(codes, scale) -> np.ndarray:
    """codes: int8-ish sequence, scale: float32 scalar (0 for a null vector)."""
    if codes is None or scale is None:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(codes, dtype=np.float32) * np.float32(scale)


def embedding_matrix(
    df: pd.DataFrame, emb_col: str, scale_col: str, id_col: str = SONG_ID_COL
) -> tuple[list[str], np.ndarray]:
    """Dequantizes every row's embedding, dropping rows with a null/empty
    vector. Only use on a SMALL subset (e.g. a validation sample) -- the full
    catalog (8M+ tracks) does not fit densely in memory; see
    src/candidates.py::FaissEmbeddingModel for the full-catalog path."""
    ids: list[str] = []
    vectors: list[np.ndarray] = []
    for song_id, codes, scale in zip(df[id_col], df[emb_col], df[scale_col]):
        vec = dequantize(codes, scale)
        if vec.size == 0:
            continue
        ids.append(song_id)
        vectors.append(vec)
    return ids, np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


def fetch_embeddings_for_ids(
    parquet_glob: str,
    ids: list[str],
    emb_col: str,
    scale_col: str,
    id_col: str = SONG_ID_COL,
) -> dict[str, np.ndarray]:
    """Looks up (dequantized, L2-normalized) embeddings for a small/targeted
    set of ids straight out of the parquet files via a predicate-pushdown
    filter, without ever loading the full multi-million-row table. Used to
    build query vectors for seed tracks (validation harness, Ollama judge
    prompts) against a FaissEmbeddingModel built on the full catalog."""
    if not ids:
        return {}
    con = duckdb.connect()
    rows = con.sql(
        f"""
        SELECT {id_col}, {emb_col}, {scale_col}
        FROM read_parquet('{parquet_glob}')
        WHERE {id_col} IN ({", ".join("?" for _ in ids)})
        """,
        params=list(ids),
    ).fetchall()
    out: dict[str, np.ndarray] = {}
    for song_id, codes, scale in rows:
        vec = dequantize(codes, scale)
        if vec.size == 0:
            continue
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        out[song_id] = vec
    return out


def playlists_to_tuples(
    df: pd.DataFrame,
    id_col: str = PLAYLIST_ID_COL,
    title_col: str = TITLE_COL,
    tracks_col: str = TRACKS_COL,
) -> list[tuple[str, str | None, list[str]]]:
    """Converts a playlists dataframe to the (playlist_id, title, tracks) tuples
    src/scenarios.py expects."""
    out = []
    has_title = title_col in df.columns
    for _, row in df.iterrows():
        title = row[title_col] if has_title else None
        # A missing title round-trips through a mixed str/null parquet column as
        # float('nan'), not None -- and bool(nan) is True, so normalize here.
        if title is None or (isinstance(title, float) and pd.isna(title)):
            title = None
        tracks = list(row[tracks_col]) if row[tracks_col] is not None else []
        out.append((row[id_col], title, tracks))
    return out
