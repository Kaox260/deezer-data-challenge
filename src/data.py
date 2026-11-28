"""Parquet loaders + embedding dequantization for the Deezer playlist challenge.

Column names below match the challenge page as documented. If the real files use
different names once downloaded, adjust the constants here only — everything else
in src/ reads through these functions.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

PLAYLIST_ID_COL = "playlist_id"
TITLE_COL = "playlist_title"
TRACKS_COL = "tracks"

SONG_ID_COL = "song_id"
SONG_TITLE_COL = "song_title"
ARTIST_COL = "artist_name"
POPULARITY_COL = "popularity_rank"
COLLAB_EMB_COL = "collaborative_embedding"
COLLAB_SCALE_COL = "collaborative_embedding_scale"
AUDIO_EMB_COL = "audio_embedding"
AUDIO_SCALE_COL = "audio_embedding_scale"


def _read_glob(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def load_playlists_train(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/train/playlists_train-*.parquet")


def load_playlists_test(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/playlists/test-input/playlists_test_input-*.parquet")


def load_tracks_metadata(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/tracks/tracks_metadata-*.parquet")


def load_audio_embeddings(data_dir: str = "data") -> pd.DataFrame:
    return _read_glob(f"{data_dir}/embeddings-audio/tracks_audio_embeddings-*.parquet")


def dequantize(codes, scale) -> np.ndarray:
    """codes: int8-ish sequence, scale: float32 scalar (0 for a null vector)."""
    if codes is None or scale is None:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(codes, dtype=np.float32) * np.float32(scale)


def embedding_matrix(
    df: pd.DataFrame, emb_col: str, scale_col: str, id_col: str = SONG_ID_COL
) -> tuple[list[str], np.ndarray]:
    """Dequantizes every row's embedding, dropping rows with a null/empty vector.
    Returns (song_ids_in_order, matrix[n_tracks, dim])."""
    ids: list[str] = []
    vectors: list[np.ndarray] = []
    for song_id, codes, scale in zip(df[id_col], df[emb_col], df[scale_col]):
        vec = dequantize(codes, scale)
        if vec.size == 0:
            continue
        ids.append(song_id)
        vectors.append(vec)
    return ids, np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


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
