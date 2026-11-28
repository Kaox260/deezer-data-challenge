"""Artist/album continuation retriever (the handoff's `meta` source, 0.104
alone): recommends tracks by the same artist(s)/album(s) as the seed
tracks, ranked by catalog popularity. Uses tracks_metadata's official
artist_id/album_id (exact-match integer ids, not the string-normalized
artist_name src/candidates.py's models never needed) -- no external data.
"""
from __future__ import annotations

import pandas as pd

from src.data import ALBUM_ID_COL, ARTIST_ID_COL, POPULARITY_COL, SONG_ID_COL

ALBUM_MATCH_SCORE = 2.0
ARTIST_MATCH_SCORE = 1.0


class ArtistAlbumModel:
    def __init__(self) -> None:
        self.song_to_artist: dict[str, object] = {}
        self.song_to_album: dict[str, object] = {}
        self.artist_to_songs: dict[object, list[str]] = {}
        self.album_to_songs: dict[object, list[str]] = {}
        self.popularity: dict[str, float] = {}

    def fit(self, tracks_df: pd.DataFrame) -> "ArtistAlbumModel":
        self.popularity = dict(zip(tracks_df[SONG_ID_COL], tracks_df[POPULARITY_COL]))
        self.song_to_artist = dict(zip(tracks_df[SONG_ID_COL], tracks_df[ARTIST_ID_COL]))
        self.song_to_album = dict(zip(tracks_df[SONG_ID_COL], tracks_df[ALBUM_ID_COL]))

        # Sort once by popularity descending so every artist/album's song
        # list is already popularity-ranked -- no per-query sort needed.
        ordered = tracks_df.sort_values(POPULARITY_COL, ascending=False)
        artist_to_songs: dict[object, list[str]] = {}
        album_to_songs: dict[object, list[str]] = {}
        for song_id, artist_id, album_id in zip(
            ordered[SONG_ID_COL], ordered[ARTIST_ID_COL], ordered[ALBUM_ID_COL]
        ):
            if artist_id is not None:
                artist_to_songs.setdefault(artist_id, []).append(song_id)
            if album_id is not None:
                album_to_songs.setdefault(album_id, []).append(song_id)
        self.artist_to_songs = artist_to_songs
        self.album_to_songs = album_to_songs
        return self

    def recommend_scored(
        self, seed_tracks: list[str], title: str | None = None, k: int = 50
    ) -> list[tuple[str, float]]:
        exclude = set(seed_tracks)
        seed_artists = {self.song_to_artist.get(t) for t in seed_tracks} - {None}
        seed_albums = {self.song_to_album.get(t) for t in seed_tracks} - {None}

        scores: dict[str, float] = {}
        for album_id in seed_albums:
            for song_id in self.album_to_songs.get(album_id, []):
                if song_id not in exclude:
                    scores[song_id] = max(scores.get(song_id, 0.0), ALBUM_MATCH_SCORE)
        for artist_id in seed_artists:
            for song_id in self.artist_to_songs.get(artist_id, []):
                if song_id not in exclude:
                    scores.setdefault(song_id, ARTIST_MATCH_SCORE)

        if not scores:
            return []
        ranked = sorted(
            scores.items(), key=lambda kv: (-kv[1], -self.popularity.get(kv[0], 0.0))
        )
        return ranked[:k]
