"""Per-playlist model selection: the actual 'judge'.

Default rule for every scenario: whichever model measured higher on the local
validation harness (src/scenarios.py + src/eval.py) for that scenario wins —
real NDCG/Recall, not a guess.

For title-bearing scenarios only, an Ollama fit-score (src/judge_ollama.py) can
override that default when the two candidate lists clearly differ in thematic
fit to the playlist title. A small margin avoids flipping the choice on noise.
"""
from __future__ import annotations

from src.scenarios import TITLE_BEARING_SCENARIOS

JUDGE_MARGIN = 1.0  # min |score_a - score_b| (on a 1-10 scale) to override the default


def pick_winner(
    scenario: str,
    validated_winner: str,
    judge_scores: dict | None = None,
    margin: float = JUDGE_MARGIN,
) -> str:
    """Returns 'A' or 'B'."""
    if scenario in TITLE_BEARING_SCENARIOS and judge_scores is not None:
        diff = judge_scores["score_a"] - judge_scores["score_b"]
        if abs(diff) >= margin:
            return "A" if diff > 0 else "B"
    return validated_winner


def build_predictions(
    test_cases: list[dict],
    preds_a: dict[str, list[str]],
    preds_b: dict[str, list[str]],
    validated_winners: dict[str, str],
    judge_scores_by_playlist: dict[str, dict] | None = None,
) -> dict[str, list[str]]:
    """test_cases: list of {"playlist_id", "scenario"}.
    preds_a/preds_b: playlist_id -> ranked list of up to 50 track_ids.
    validated_winners: scenario -> 'A' or 'B', from the validation harness.
    judge_scores_by_playlist: optional playlist_id -> {"score_a", "score_b"}.
    Returns playlist_id -> final ranked list of 50 track_ids.
    """
    judge_scores_by_playlist = judge_scores_by_playlist or {}
    final: dict[str, list[str]] = {}
    for case in test_cases:
        playlist_id = case["playlist_id"]
        scenario = case["scenario"]
        winner = pick_winner(
            scenario,
            validated_winners.get(scenario, "A"),
            judge_scores_by_playlist.get(playlist_id),
        )
        final[playlist_id] = preds_a[playlist_id] if winner == "A" else preds_b[playlist_id]
    return final
