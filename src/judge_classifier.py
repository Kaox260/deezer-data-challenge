"""Judge v2: a real scikit-learn classifier that predicts which model (A or
B) wins a given playlist-completion case, instead of judge_ollama.py's fixed
margin rule or the single per-scenario aggregate winner in ensemble.py.

Training labels are the REAL winner measured by the local validation harness
(src/scenarios.py builds the scenario-masked cases, src/eval.py scores each
model's actual recommend() output against the real held-out truth with
NDCG@50/Recall@50/harmonic score) -- one label per playlist case, not a
per-scenario average. Features mix:
  - the case itself (scenario, seed count, title length)
  - Spotify genre/popularity/mood-proxy stats of the seed tracks and of each
    model's candidate list (src/spotify_enrich.py)
  - the Ollama judge's thematic-fit score for each model (src/judge_ollama.py,
    qwen2.5-coder:3b), for title-bearing scenarios

Usage (fits Model A/B locally -- see notebooks/ for the full-scale Kaggle/
Colab versions; --max-playlists/--audio-glob let you cap this to a size that
finishes on a laptop):

    .venv/bin/python -m src.judge_classifier \
        --data-dir data --max-playlists 80000 --n-per-scenario 100 \
        --audio-glob "data/embeddings-audio/tracks_audio_embeddings-part-000[1-6].parquet" \
        --model-out outputs/judge_classifier.joblib
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import dataclass, field

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.candidates import ALSModel, FaissEmbeddingModel
from src.data import (
    ARTIST_COL,
    SONG_ID_COL,
    SONG_TITLE_COL,
    load_playlists_train,
    load_tracks_metadata,
    playlists_to_tuples,
)
from src.eval import score_playlist
from src.judge_ollama import DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL
from src.judge_ollama import NEUTRAL_SCORE, score_fit
from src.scenarios import SCENARIOS, TITLE_BEARING_SCENARIOS, build_validation_set
from src.spotify_enrich import NUMERIC_FEATURE_COLS as SPOTIFY_NUMERIC_COLS
from src.spotify_enrich import aggregate_track_features, build_track_enrichment

K = 50
CANDIDATE_PREFIXES = ("seed", "a", "b")

NUMERIC_FEATURE_COLUMNS = (
    ["n_seed", "title_len"]
    + [f"{p}_{col}_mean" for p in CANDIDATE_PREFIXES for col in SPOTIFY_NUMERIC_COLS]
    + [f"{p}_match_rate" for p in CANDIDATE_PREFIXES]
    + [f"{p}_top_genre_share" for p in CANDIDATE_PREFIXES]
    + ["ollama_score_a", "ollama_score_b", "ollama_score_diff"]
)
CATEGORICAL_FEATURE_COLUMNS = ["scenario", "has_title"] + [
    f"{p}_dominant_genre" for p in CANDIDATE_PREFIXES
]
ALL_FEATURE_COLUMNS = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


@dataclass
class CaseRecord:
    playlist_id: str
    scenario: str
    title: str | None
    seed_tracks: list[str]
    preds_a: list[str]
    preds_b: list[str]
    score_a: float
    score_b: float
    label: str = field(init=False)

    def __post_init__(self) -> None:
        self.label = "A" if self.score_a > self.score_b else "B"


def fit_local_models(
    data_dir: str,
    max_playlists: int | None,
    audio_glob: str | None,
    seed: int,
    als_kwargs: dict | None = None,
    faiss_kwargs: dict | None = None,
) -> tuple[ALSModel, FaissEmbeddingModel, pd.DataFrame, list[tuple]]:
    """Fits a real Model A (ALS) and Model B (FAISS) on the local dataset,
    same approach as notebooks/model_a_kaggle.ipynb / model_b_colab.ipynb,
    optionally capped for a tractable local run. Returns the fitted models,
    the tracks metadata table, and the (playlist_id, title, tracks) tuples
    the validation cases get built from."""
    playlists_df = load_playlists_train(data_dir)
    if max_playlists is not None and max_playlists < len(playlists_df):
        playlists_df = playlists_df.sample(n=max_playlists, random_state=seed).reset_index(drop=True)
    tracks_df = load_tracks_metadata(data_dir)

    als_kwargs = als_kwargs or {}
    model_a = ALSModel(**als_kwargs).fit(playlists_df, tracks_df)

    audio_glob = audio_glob or f"{data_dir}/embeddings-audio/tracks_audio_embeddings-part-*.parquet"
    faiss_kwargs = faiss_kwargs or {}
    faiss_kwargs.setdefault("dim", 1024)
    model_b = FaissEmbeddingModel(**faiss_kwargs).fit_from_parquet(
        audio_glob,
        emb_col="audio_embedding",
        scale_col="audio_embedding_scale",
        tracks_df_for_popularity=tracks_df,
    )

    playlists_tuples = playlists_to_tuples(playlists_df)
    return model_a, model_b, tracks_df, playlists_tuples


def build_case_records(
    model_a: ALSModel,
    model_b: FaissEmbeddingModel,
    playlists_tuples: list[tuple],
    n_per_scenario: int,
    seed: int,
    k: int = K,
) -> list[CaseRecord]:
    """Builds the same scenario-masked validation cases as the notebooks
    (src/scenarios.py), gets each model's REAL recommend() output, and scores
    each one against the real held-out truth with the REAL eval metric
    (src/eval.score_playlist) -- one label per playlist, the actual measured
    winner, not a per-scenario average."""
    cases = build_validation_set(playlists_tuples, n_per_scenario=n_per_scenario, seed=seed)

    all_seed_tracks = [t for case in cases for t in case.seed_tracks]
    model_b.prefetch_seed_vectors(all_seed_tracks)

    records = []
    for case in cases:
        pred_a = model_a.recommend(case.seed_tracks, case.title, k=k)
        pred_b = model_b.recommend(case.seed_tracks, case.title, k=k)
        score_a = score_playlist(pred_a, case.truth, k=k)["score"]
        score_b = score_playlist(pred_b, case.truth, k=k)["score"]
        records.append(
            CaseRecord(
                playlist_id=case.playlist_id,
                scenario=case.scenario,
                title=case.title,
                seed_tracks=case.seed_tracks,
                preds_a=pred_a,
                preds_b=pred_b,
                score_a=score_a,
                score_b=score_b,
            )
        )
    return records


def _top_tracks_meta(track_ids: list[str], tracks_meta: pd.DataFrame, n: int = 10) -> list[tuple[str, str]]:
    out = []
    for track_id in track_ids[:n]:
        if track_id in tracks_meta.index:
            row = tracks_meta.loc[track_id]
            out.append((row[SONG_TITLE_COL], row[ARTIST_COL]))
    return out


def build_feature_row(
    scenario: str,
    title: str | None,
    seed_tracks: list[str],
    preds_a: list[str],
    preds_b: list[str],
    enrichment: pd.DataFrame,
    ollama_score_a: float = NEUTRAL_SCORE,
    ollama_score_b: float = NEUTRAL_SCORE,
) -> dict:
    """The single-case feature builder, shared by training (extract_features,
    below) and inference time (src/ensemble.py), so there's no train/serve
    skew between the two."""
    feats: dict = {
        "scenario": scenario,
        "has_title": title is not None,
        "n_seed": len(seed_tracks),
        "title_len": len(title.split()) if title else 0,
    }
    feats.update(aggregate_track_features(seed_tracks, enrichment, "seed"))
    feats.update(aggregate_track_features(preds_a, enrichment, "a"))
    feats.update(aggregate_track_features(preds_b, enrichment, "b"))
    feats["ollama_score_a"] = ollama_score_a
    feats["ollama_score_b"] = ollama_score_b
    feats["ollama_score_diff"] = ollama_score_a - ollama_score_b
    return feats


def extract_features(
    records: list[CaseRecord],
    enrichment: pd.DataFrame,
    tracks_meta: pd.DataFrame,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    use_ollama: bool = True,
    drop_ties: bool = True,
) -> pd.DataFrame:
    """Turns CaseRecords into the classifier's training table. Ties
    (score_a == score_b -- e.g. title_only cases, where both models fall back
    to the identical popularity ranking) carry no A-vs-B signal and are
    dropped by default; ensemble.py still has the per-scenario validated
    winner to fall back on for those.
    """
    rows = []
    n_ties = 0
    for rec in records:
        if rec.score_a == rec.score_b:
            n_ties += 1
            if drop_ties:
                continue

        ollama_a = ollama_b = NEUTRAL_SCORE
        if use_ollama and rec.scenario in TITLE_BEARING_SCENARIOS and rec.title:
            meta_a = _top_tracks_meta(rec.preds_a, tracks_meta)
            meta_b = _top_tracks_meta(rec.preds_b, tracks_meta)
            ollama_a = score_fit(rec.title, meta_a, model=ollama_model)
            ollama_b = score_fit(rec.title, meta_b, model=ollama_model)

        feats = build_feature_row(
            rec.scenario, rec.title, rec.seed_tracks, rec.preds_a, rec.preds_b,
            enrichment, ollama_a, ollama_b,
        )
        feats["label"] = rec.label
        feats["playlist_id"] = rec.playlist_id
        rows.append(feats)

    if n_ties:
        print(f"  dropped {n_ties} exact-tie cases (no A-vs-B signal)" if drop_ties
              else f"  kept {n_ties} exact-tie cases")
    return pd.DataFrame(rows)


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURE_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURE_COLUMNS),
        ]
    )
    clf = GradientBoostingClassifier(random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def train(features_df: pd.DataFrame, test_size: float = 0.2, seed: int = 0) -> tuple[Pipeline, dict]:
    X = features_df[ALL_FEATURE_COLUMNS]
    y = features_df["label"]

    if y.nunique() < 2:
        raise ValueError(
            f"Only one label class in {len(y)} cases ({dict(Counter(y))}) -- one model swept "
            "every case, likely because --audio-glob/--max-playlists gives Model B too small a "
            "candidate pool to compete with Model A. Widen the sample so both models win sometimes."
        )

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    label_counts = Counter(y)
    majority_share = max(label_counts.values()) / len(y)
    metrics = {
        "n_total": len(y),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "label_counts": dict(label_counts),
        "majority_baseline_accuracy": majority_share,
        "accuracy": accuracy_score(y_test, preds),
        "report": classification_report(y_test, preds, output_dict=True, zero_division=0),
    }
    return pipeline, metrics


def predict_proba_a(pipeline: Pipeline, feature_row: dict) -> float:
    """Returns P(model A wins) for a single inference-time case (built via
    build_feature_row)."""
    df = pd.DataFrame([feature_row])[ALL_FEATURE_COLUMNS]
    proba = pipeline.predict_proba(df)[0]
    classes = list(pipeline.classes_)
    return float(proba[classes.index("A")])


def save_model(pipeline: Pipeline, path: str) -> None:
    joblib.dump({"pipeline": pipeline, "feature_columns": ALL_FEATURE_COLUMNS}, path)


def load_model(path: str) -> Pipeline:
    bundle = joblib.load(path)
    return bundle["pipeline"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--model-out", default="outputs/judge_classifier.joblib")
    parser.add_argument("--n-per-scenario", type=int, default=100)
    parser.add_argument(
        "--max-playlists", type=int, default=None,
        help="Cap on playlists used to fit Model A/B locally (full ~1.1M dataset if omitted).",
    )
    parser.add_argument(
        "--audio-glob", default=None,
        help="Glob for Model B's audio-embedding parquet parts (full catalog glob if omitted).",
    )
    parser.add_argument("--spotify-top-n", type=int, default=10_000)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--no-ollama", action="store_true", help="Skip Ollama scoring (faster, weaker features).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    print(f"Fitting Model A (ALS) / Model B (FAISS) locally (max_playlists={args.max_playlists}) ...")
    model_a, model_b, tracks_df, playlists_tuples = fit_local_models(
        args.data_dir, args.max_playlists, args.audio_glob, args.seed,
    )
    print(f"  done in {time.time() - t0:.0f}s")

    t0 = time.time()
    print(f"Building {args.n_per_scenario}-per-scenario validation cases and scoring both models ...")
    records = build_case_records(model_a, model_b, playlists_tuples, args.n_per_scenario, args.seed)
    print(f"  {len(records)} cases scored in {time.time() - t0:.0f}s")

    t0 = time.time()
    print(f"Building Spotify enrichment table (top {args.spotify_top_n} tracks) ...")
    enrichment = build_track_enrichment(args.data_dir, top_n=args.spotify_top_n)
    print(f"  {len(enrichment)} Deezer tracks enriched in {time.time() - t0:.0f}s")

    tracks_meta = tracks_df.set_index(SONG_ID_COL)[[SONG_TITLE_COL, ARTIST_COL]]

    t0 = time.time()
    print(f"Extracting features (Ollama model: {args.ollama_model}, enabled={not args.no_ollama}) ...")
    features_df = extract_features(
        records, enrichment, tracks_meta, ollama_model=args.ollama_model, use_ollama=not args.no_ollama,
    )
    print(f"  {len(features_df)} labeled cases in {time.time() - t0:.0f}s")
    print("  label distribution:", dict(Counter(features_df["label"])))

    pipeline, metrics = train(features_df, seed=args.seed)
    print(f"Accuracy: {metrics['accuracy']:.3f} (majority baseline: {metrics['majority_baseline_accuracy']:.3f}, "
          f"n_train={metrics['n_train']}, n_test={metrics['n_test']})")

    save_model(pipeline, args.model_out)
    print(f"Saved classifier to {args.model_out}")


if __name__ == "__main__":
    main()
