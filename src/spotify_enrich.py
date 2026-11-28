"""Enriches the Deezer catalog with Spotify genre/popularity/mood-proxy
features (danceability, energy, valence, ...), joined by a normalized
title+artist key since there's no shared track id between the two catalogs.

Source: Kaggle's "Spotify Tracks Dataset" (maharshipandya/-spotify-tracks-dataset,
114k tracks, 114 genres). We keep only its ~10k most popular tracks (by
Spotify's own `popularity` field) before joining -- that's the slice most
likely to actually appear in a Deezer playlist, and keeps the join small.
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

import pandas as pd

from src.data import ARTIST_COL, SONG_ID_COL, SONG_TITLE_COL, load_tracks_metadata

KAGGLE_DATASET = "maharshipandya/-spotify-tracks-dataset"
TOP_N_DEFAULT = 10_000

GENRE_COL = "track_genre"
NUMERIC_FEATURE_COLS = [
    "spotify_popularity",
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "loudness",
    "mode",
    "explicit",
]


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_title(title) -> str:
    s = _strip_accents(str(title)).lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)  # drop "(feat. X)", "(Remastered)", ...
    s = re.sub(r"\b(feat|ft|featuring)\.?\s+.*", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def normalize_artist(artist) -> str:
    # Spotify's `artists` column joins every collaborator with ";"; Deezer's
    # artist_name is normally just the primary artist -- compare on that.
    s = _strip_accents(str(artist)).lower()
    s = re.split(r";|,|&| and | feat | ft ", s)[0]
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def join_key(title, artist) -> str:
    return f"{normalize_title(title)}|{normalize_artist(artist)}"


def download_spotify_dataset(dest_dir: str | Path = "data/spotify") -> Path:
    """Downloads the Kaggle Spotify tracks dataset via the `kaggle` CLI
    (expects ~/.kaggle/kaggle.json credentials, same as this repo's own
    dataset). No-op if already downloaded."""
    dest = Path(dest_dir)
    csv_path = dest / "dataset.csv"
    if csv_path.exists():
        return csv_path
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
        check=True,
    )
    if not csv_path.exists():
        raise FileNotFoundError(f"Kaggle download did not produce {csv_path}")
    return csv_path


def load_top_spotify_tracks(csv_path: str | Path, top_n: int = TOP_N_DEFAULT) -> pd.DataFrame:
    """Dedupes Spotify's dataset (the same track is often repeated once per
    genre tag) keeping the highest-popularity row, then keeps the top_n most
    popular tracks and adds the normalized join_key column."""
    df = pd.read_csv(csv_path)
    df = df.sort_values("popularity", ascending=False).drop_duplicates(
        subset=["track_name", "artists"]
    )
    df = df.head(top_n).copy()
    df["join_key"] = [join_key(t, a) for t, a in zip(df["track_name"], df["artists"])]
    df = df.rename(columns={"popularity": "spotify_popularity"})
    df["explicit"] = df["explicit"].astype(float)
    df = df.drop_duplicates(subset="join_key")
    return df[["join_key", GENRE_COL, *NUMERIC_FEATURE_COLS]]


def build_track_enrichment(
    data_dir: str = "data",
    top_n: int = TOP_N_DEFAULT,
    cache_path: str | Path = "data/spotify/deezer_enrichment.parquet",
    force: bool = False,
) -> pd.DataFrame:
    """Returns a DataFrame indexed by Deezer song_id with Spotify genre +
    numeric mood/popularity columns, for whichever Deezer tracks matched one
    of the top `top_n` most popular Spotify tracks by normalized
    title+artist. Cached to `cache_path` (gitignored, under data/) since the
    join scans the full ~8M-row Deezer tracks_metadata table."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        return pd.read_parquet(cache_path).set_index(SONG_ID_COL)

    csv_path = download_spotify_dataset(Path(data_dir) / "spotify")
    spotify_top = load_top_spotify_tracks(csv_path, top_n)

    tracks = load_tracks_metadata(data_dir)[[SONG_ID_COL, SONG_TITLE_COL, ARTIST_COL]].copy()
    tracks["join_key"] = [
        join_key(t, a) for t, a in zip(tracks[SONG_TITLE_COL], tracks[ARTIST_COL])
    ]
    merged = tracks.merge(spotify_top, on="join_key", how="inner")
    merged = merged.drop_duplicates(subset=SONG_ID_COL).drop(
        columns=["join_key", SONG_TITLE_COL, ARTIST_COL]
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(cache_path, index=False)
    return merged.set_index(SONG_ID_COL)


def aggregate_track_features(track_ids: list[str], enrichment: pd.DataFrame, prefix: str) -> dict:
    """Mean of each numeric Spotify feature + match rate + dominant genre,
    over whichever of `track_ids` matched the enrichment table. Always
    returns a dense dict (0.0 / "unknown" when nothing matched) so every
    case produces the same feature shape for the classifier -- match_rate
    itself still carries the "nothing matched" signal.
    """
    matched_ids = [t for t in track_ids if t in enrichment.index]
    out = {f"{prefix}_match_rate": len(matched_ids) / len(track_ids) if track_ids else 0.0}
    sub = enrichment.loc[matched_ids] if matched_ids else enrichment.iloc[0:0]
    for col in NUMERIC_FEATURE_COLS:
        out[f"{prefix}_{col}_mean"] = float(sub[col].mean()) if len(sub) else 0.0
    if len(sub):
        genre_counts = sub[GENRE_COL].value_counts(normalize=True)
        out[f"{prefix}_dominant_genre"] = str(genre_counts.index[0])
        out[f"{prefix}_top_genre_share"] = float(genre_counts.iloc[0])
    else:
        out[f"{prefix}_dominant_genre"] = "unknown"
        out[f"{prefix}_top_genre_share"] = 0.0
    return out
