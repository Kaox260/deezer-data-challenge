"""Per-playlist model selection: the actual 'judge'.

Three signals, tried in order of how much per-playlist evidence they carry:

1. Judge v2 (src/judge_classifier.py): a scikit-learn classifier trained on
   the REAL per-playlist winner measured by the local validation harness
   (src/scenarios.py + src/eval.py), using Spotify genre/popularity/mood
   features (src/spotify_enrich.py) and the Ollama judge score as features.
   Used whenever a prediction is confident enough (margin away from a 50/50
   toss-up) -- it's the only signal that looks at the actual playlist.
2. Judge v1: an Ollama fit-score (src/judge_ollama.py), title-bearing
   scenarios only, overrides when the two candidate lists clearly differ in
   thematic fit to the playlist title. Margin avoids flipping on noise.
3. Default: whichever model measured higher on the local validation harness
   for that scenario as a whole — real NDCG/Recall, not a guess.

Judge v2 is optional per call (omit classifier_proba to skip straight to
v1/default), so this stays usable before a classifier has been trained.
"""
from __future__ import annotations

from src.scenarios import TITLE_BEARING_SCENARIOS

JUDGE_MARGIN = 1.0  # min |score_a - score_b| (on a 1-10 scale) to override the default
CLASSIFIER_MARGIN = 0.1  # min |proba_a - 0.5| for judge_classifier to override the default


def pick_winner(
    scenario: str,
    validated_winner: str,
    judge_scores: dict | None = None,
    margin: float = JUDGE_MARGIN,
    classifier_proba_a: float | None = None,
    classifier_margin: float = CLASSIFIER_MARGIN,
) -> str:
    """Returns 'A' or 'B'."""
    if classifier_proba_a is not None:
        if classifier_proba_a - 0.5 >= classifier_margin:
            return "A"
        if 0.5 - classifier_proba_a >= classifier_margin:
            return "B"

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
    classifier_proba_by_playlist: dict[str, float] | None = None,
) -> dict[str, list[str]]:
    """test_cases: list of {"playlist_id", "scenario"}.
    preds_a/preds_b: playlist_id -> ranked list of up to 50 track_ids.
    validated_winners: scenario -> 'A' or 'B', from the validation harness.
    judge_scores_by_playlist: optional playlist_id -> {"score_a", "score_b"}.
    classifier_proba_by_playlist: optional playlist_id -> P(model A wins),
        from judge_classifier.predict_proba_a -- see src/judge_classifier.py
        and src/judge_classifier.build_feature_row for how to build it per
        test playlist.
    Returns playlist_id -> final ranked list of 50 track_ids.
    """
    judge_scores_by_playlist = judge_scores_by_playlist or {}
    classifier_proba_by_playlist = classifier_proba_by_playlist or {}
    final: dict[str, list[str]] = {}
    for case in test_cases:
        playlist_id = case["playlist_id"]
        scenario = case["scenario"]
        winner = pick_winner(
            scenario,
            validated_winners.get(scenario, "A"),
            judge_scores_by_playlist.get(playlist_id),
            classifier_proba_a=classifier_proba_by_playlist.get(playlist_id),
        )
        final[playlist_id] = preds_a[playlist_id] if winner == "A" else preds_b[playlist_id]
    return final
