"""Writes the final submission CSV in the exact format the challenge expects:
playlist_id,rank,track_id — 50 distinct, ranked rows per test playlist, no track
already given as a seed.
"""
from __future__ import annotations

import csv

EXPECTED_K = 50


def validate_predictions(
    predictions: dict[str, list[str]],
    seed_tracks_by_playlist: dict[str, list[str]],
    k: int = EXPECTED_K,
) -> list[str]:
    """Returns a list of problem descriptions; empty list means it's clean."""
    problems = []
    for playlist_id, tracks in predictions.items():
        if len(tracks) != k:
            problems.append(f"{playlist_id}: {len(tracks)} tracks, expected {k}")
            continue
        if len(set(tracks)) != k:
            problems.append(f"{playlist_id}: duplicate track_id in prediction")
        seeds = set(seed_tracks_by_playlist.get(playlist_id, []))
        overlap = seeds & set(tracks)
        if overlap:
            problems.append(f"{playlist_id}: recommends seed track(s) {overlap}")
    return problems


def write_submission(predictions: dict[str, list[str]], out_path: str, k: int = EXPECTED_K) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["playlist_id", "rank", "track_id"])
        for playlist_id, tracks in predictions.items():
            for rank, track_id in enumerate(tracks[:k], start=1):
                writer.writerow([playlist_id, rank, track_id])
