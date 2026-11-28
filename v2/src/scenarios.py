"""Builds the 6 test-input seed scenarios from a full train playlist, so we can
measure real NDCG@50/Recall@50 offline instead of guessing.

Scenario definitions (mirrors the challenge's test-input distribution):
  title_only          -> title, no tracks
  title_plus_first1   -> title, first track
  first5_no_title     -> no title, first 5 tracks
  first10_no_title    -> no title, first 10 tracks
  title_plus_first10  -> title, first 10 tracks
  title_plus_random25 -> title, 25 tracks drawn at random from the playlist

Each scenario needs the playlist to have enough remaining tracks left over to
serve as ground truth, so a minimum playlist length gates which playlists can be
used for which scenario.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# (min playlist length required, seed-track count) per scenario; min length must
# leave at least a few tracks held out as ground truth.
SCENARIOS = {
    "title_only": {"min_len": 3, "seed_n": 0, "has_title": True, "random_seed": False},
    "title_plus_first1": {"min_len": 4, "seed_n": 1, "has_title": True, "random_seed": False},
    "first5_no_title": {"min_len": 8, "seed_n": 5, "has_title": False, "random_seed": False},
    "first10_no_title": {"min_len": 13, "seed_n": 10, "has_title": False, "random_seed": False},
    "title_plus_first10": {"min_len": 13, "seed_n": 10, "has_title": True, "random_seed": False},
    "title_plus_random25": {"min_len": 28, "seed_n": 25, "has_title": True, "random_seed": True},
}


# Maps (title present?, seed-track count) on a real test playlist back to the
# scenario name, so ensemble.py knows which validated winner / judge rule applies.
_INFER_TABLE = {
    (True, 0): "title_only",
    (True, 1): "title_plus_first1",
    (False, 5): "first5_no_title",
    (False, 10): "first10_no_title",
    (True, 10): "title_plus_first10",
    (True, 25): "title_plus_random25",
}

TITLE_BEARING_SCENARIOS = {
    name for name, spec in SCENARIOS.items() if spec["has_title"]
}


def infer_scenario(title: str | None, seed_tracks: list[str]) -> str | None:
    # A missing title can arrive as float('nan') (e.g. round-tripped through a
    # mixed str/null parquet column) rather than None -- bool(nan) is True, so
    # check for a real non-empty string explicitly instead of truthiness.
    has_title = isinstance(title, str) and title != ""
    return _INFER_TABLE.get((has_title, len(seed_tracks)))


@dataclass
class ScenarioCase:
    scenario: str
    playlist_id: str
    title: str | None
    seed_tracks: list[str]
    truth: set[str]


def build_case(
    scenario: str,
    playlist_id: str,
    title: str | None,
    tracks: list[str],
    rng: random.Random,
) -> ScenarioCase | None:
    spec = SCENARIOS[scenario]
    if len(tracks) < spec["min_len"]:
        return None

    if spec["random_seed"]:
        seed_tracks = rng.sample(tracks, spec["seed_n"])
    else:
        seed_tracks = tracks[: spec["seed_n"]]

    truth = set(tracks) - set(seed_tracks)
    if not truth:
        return None

    return ScenarioCase(
        scenario=scenario,
        playlist_id=playlist_id,
        title=title if spec["has_title"] else None,
        seed_tracks=seed_tracks,
        truth=truth,
    )


def build_validation_set(
    playlists: list[tuple[str, str | None, list[str]]],
    n_per_scenario: int = 300,
    seed: int = 0,
) -> list[ScenarioCase]:
    """playlists: list of (playlist_id, title, tracks). Samples up to
    n_per_scenario playlists per scenario (without replacement across scenarios,
    so no single playlist dominates every bucket)."""
    rng = random.Random(seed)
    shuffled = playlists[:]
    rng.shuffle(shuffled)

    cases: list[ScenarioCase] = []
    for scenario in SCENARIOS:
        count = 0
        for playlist_id, title, tracks in shuffled:
            if count >= n_per_scenario:
                break
            case = build_case(scenario, playlist_id, title, tracks, rng)
            if case is not None:
                cases.append(case)
                count += 1
    return cases
