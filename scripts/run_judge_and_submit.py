"""Local orchestration: loads both models' test predictions + validation
scores, runs the Ollama judge on title-bearing scenarios, and writes the final
submission CSV.

Usage:
    .venv/bin/python scripts/run_judge_and_submit.py \
        --data-dir data --outputs-dir outputs --out outputs/submission.csv

Expects, in --outputs-dir (produced by the Kaggle/Colab notebooks):
    model_a_preds.parquet, model_a_validation.json
    model_b_preds.parquet, model_b_validation.json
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
from src.judge_ollama import judge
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

    test_cases = []
    judge_scores_by_playlist: dict[str, dict] = {}
    judged = 0
    start = time.time()
    for playlist_id, title, seed_tracks in test_tuples:
        scenario = infer_scenario(title, seed_tracks)
        if scenario is None:
            print(f"WARNING: could not infer scenario for {playlist_id} "
                  f"(title={bool(title)}, n_seed={len(seed_tracks)}) -- skipping judge, using default winner")
            scenario = next(iter(SCENARIOS))
        test_cases.append({"playlist_id": playlist_id, "scenario": scenario})

        if scenario in TITLE_BEARING_SCENARIOS and playlist_id in preds_a and playlist_id in preds_b:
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

    print(f"Ollama-judged {judged} title-bearing playlists in {time.time() - start:.0f}s")

    final = build_predictions(test_cases, preds_a, preds_b, validated_winners, judge_scores_by_playlist)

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
