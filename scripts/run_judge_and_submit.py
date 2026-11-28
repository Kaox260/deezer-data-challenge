"""Local orchestration: loads both models' test predictions + validation
scores, runs the judge classifier (v2) and the Ollama judge (v1) on title-
bearing scenarios, and writes the final submission CSV.

Usage:
    .venv/bin/python scripts/run_judge_and_submit.py \
        --data-dir data --outputs-dir outputs --out outputs/submission.csv

Expects, in --outputs-dir (produced by the Kaggle/Colab notebooks):
    model_a_preds.parquet, model_a_validation.json
    model_b_preds.parquet, model_b_validation.json

Optionally, a trained judge_classifier.joblib (--classifier-model, see
src/judge_classifier.py) -- if missing, falls back to the Ollama judge +
per-scenario default winner only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import load_playlists_test, load_tracks_metadata, playlists_to_tuples, SONG_ID_COL, SONG_TITLE_COL, ARTIST_COL
from src.scenarios import infer_scenario, TITLE_BEARING_SCENARIOS, SCENARIOS
from src.ensemble import build_predictions
from src.judge_classifier import build_feature_row, load_model, predict_proba_a
from src.judge_ollama import judge, NEUTRAL_SCORE
from src.spotify_enrich import build_track_enrichment
from src.submit import validate_predictions, write_submission


def load_preds(path: Path) -> dict[str, list[str]]:
    df = pd.read_parquet(path)
    return {row.playlist_id: list(row.track_ids) for row in df.itertuples()}


def load_validation(path: Path) -> dict[str, float]:
    with open(path) as f:
        raw = json.load(f)
    return {scenario: metrics["score"] for scenario, metrics in raw.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--out", default="outputs/submission.csv")
    parser.add_argument(
        "--max-judged",
        type=int,
        default=None,
        help="Cap on how many title-bearing playlists get an Ollama judge call "
        "(default: all of them). Use this to sanity-check runtime first.",
    )
    parser.add_argument("--ollama-model", default="llama3.2:latest")
    parser.add_argument(
        "--classifier-model",
        default="outputs/judge_classifier.joblib",
        help="Path to a trained judge classifier (src/judge_classifier.py). "
        "If missing, falls back to the Ollama judge + per-scenario default winner only.",
    )
    parser.add_argument(
        "--spotify-top-n",
        type=int,
        default=10_000,
        help="Must match the --spotify-top-n used when the classifier was trained, "
        "else the Spotify enrichment join won't match the training features.",
    )
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    preds_a = load_preds(outputs_dir / "model_a_preds.parquet")
    preds_b = load_preds(outputs_dir / "model_b_preds.parquet")
    val_a = load_validation(outputs_dir / "model_a_validation.json")
    val_b = load_validation(outputs_dir / "model_b_validation.json")

    validated_winners = {
        scenario: "A" if val_a.get(scenario, 0) >= val_b.get(scenario, 0) else "B"
        for scenario in SCENARIOS
    }
    print("Validated per-scenario winners:")
    for scenario, winner in validated_winners.items():
        print(f"  {scenario:22s} -> {winner}  (A={val_a.get(scenario, 0):.3f} B={val_b.get(scenario, 0):.3f})")

    test_df = load_playlists_test(args.data_dir)
    test_tuples = playlists_to_tuples(test_df)

    tracks_df = load_tracks_metadata(args.data_dir)
    meta = tracks_df.set_index(SONG_ID_COL)[[SONG_TITLE_COL, ARTIST_COL]]

    def top_tracks_meta(track_ids: list[str], n: int = 10) -> list[tuple[str, str]]:
        out = []
        for track_id in track_ids[:n]:
            if track_id in meta.index:
                row = meta.loc[track_id]
                out.append((row[SONG_TITLE_COL], row[ARTIST_COL]))
        return out

    classifier_pipeline = None
    enrichment = None
    classifier_path = Path(args.classifier_model)
    if classifier_path.exists():
        print(f"Loading judge classifier from {classifier_path} ...")
        classifier_pipeline = load_model(str(classifier_path))
        print(f"Building Spotify enrichment table (top {args.spotify_top_n} tracks) ...")
        enrichment = build_track_enrichment(args.data_dir, top_n=args.spotify_top_n)
    else:
        print(f"No judge classifier found at {classifier_path} -- "
              "falling back to Ollama judge + per-scenario default winner only.")

    test_cases = []
    judge_scores_by_playlist: dict[str, dict] = {}
    classifier_proba_by_playlist: dict[str, float] = {}
    judged = 0
    start = time.time()
    for playlist_id, title, seed_tracks in test_tuples:
        scenario = infer_scenario(title, seed_tracks)
        if scenario is None:
            print(f"WARNING: could not infer scenario for {playlist_id} "
                  f"(title={bool(title)}, n_seed={len(seed_tracks)}) -- skipping judge, using default winner")
            scenario = next(iter(SCENARIOS))
        test_cases.append({"playlist_id": playlist_id, "scenario": scenario})

        has_both_preds = playlist_id in preds_a and playlist_id in preds_b

        if scenario in TITLE_BEARING_SCENARIOS and has_both_preds:
            if args.max_judged is None or judged < args.max_judged:
                judge_scores_by_playlist[playlist_id] = judge(
                    title,
                    top_tracks_meta(preds_a[playlist_id]),
                    top_tracks_meta(preds_b[playlist_id]),
                    model=args.ollama_model,
                )
                judged += 1
                if judged % 200 == 0:
                    elapsed = time.time() - start
                    print(f"  judged {judged} playlists ({elapsed:.0f}s elapsed)")

        if classifier_pipeline is not None and has_both_preds:
            judge_scores = judge_scores_by_playlist.get(playlist_id)
            ollama_a = judge_scores["score_a"] if judge_scores else NEUTRAL_SCORE
            ollama_b = judge_scores["score_b"] if judge_scores else NEUTRAL_SCORE
            feature_row = build_feature_row(
                scenario, title, seed_tracks,
                preds_a[playlist_id], preds_b[playlist_id],
                enrichment, ollama_a, ollama_b,
            )
            classifier_proba_by_playlist[playlist_id] = predict_proba_a(classifier_pipeline, feature_row)

    print(f"Ollama-judged {judged} title-bearing playlists in {time.time() - start:.0f}s")
    if classifier_pipeline is not None:
        print(f"Judge classifier scored {len(classifier_proba_by_playlist)} playlists")

    final = build_predictions(
        test_cases, preds_a, preds_b, validated_winners,
        judge_scores_by_playlist, classifier_proba_by_playlist,
    )

    seed_tracks_by_playlist = {pid: tracks for pid, _, tracks in test_tuples}
    problems = validate_predictions(final, seed_tracks_by_playlist)
    if problems:
        print(f"VALIDATION PROBLEMS ({len(problems)}):")
        for p in problems[:20]:
            print(" ", p)
        raise SystemExit("Fix the problems above before submitting.")

    write_submission(final, args.out)
    print(f"Wrote {args.out} ({len(final)} playlists x 50 rows)")


if __name__ == "__main__":
    main()
