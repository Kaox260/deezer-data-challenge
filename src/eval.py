"""NDCG@50 / Recall@50 / harmonic score, per the challenge's exact formulas."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

K = 50


def dcg_at_k(predicted: Sequence[str], truth: set[str], k: int = K) -> float:
    return sum(
        1.0 / math.log2(i + 1)
        for i, track_id in enumerate(predicted[:k], start=1)
        if track_id in truth
    )


def idcg_at_k(truth: set[str], k: int = K) -> float:
    n = min(k, len(truth))
    return sum(1.0 / math.log2(i + 1) for i in range(1, n + 1))


def ndcg_at_k(predicted: Sequence[str], truth: set[str], k: int = K) -> float:
    idcg = idcg_at_k(truth, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(predicted, truth, k) / idcg


def recall_at_k(predicted: Sequence[str], truth: set[str], k: int = K) -> float:
    if not truth:
        return 0.0
    hits = sum(1 for track_id in predicted[:k] if track_id in truth)
    return hits / len(truth)


def harmonic_score(ndcg: float, recall: float) -> float:
    if ndcg == 0.0 or recall == 0.0:
        return 0.0
    return 2 * ndcg * recall / (ndcg + recall)


def score_playlist(predicted: Sequence[str], truth: set[str], k: int = K) -> dict:
    ndcg = ndcg_at_k(predicted, truth, k)
    recall = recall_at_k(predicted, truth, k)
    return {"ndcg": ndcg, "recall": recall, "score": harmonic_score(ndcg, recall)}


def score_many(cases: Iterable[tuple[Sequence[str], set[str]]], k: int = K) -> dict:
    """cases: iterable of (predicted_list, truth_set). Returns averaged metrics."""
    ndcgs, recalls = [], []
    for predicted, truth in cases:
        ndcgs.append(ndcg_at_k(predicted, truth, k))
        recalls.append(recall_at_k(predicted, truth, k))
    if not ndcgs:
        return {"ndcg": 0.0, "recall": 0.0, "score": 0.0, "n": 0}
    mean_ndcg = sum(ndcgs) / len(ndcgs)
    mean_recall = sum(recalls) / len(recalls)
    return {
        "ndcg": mean_ndcg,
        "recall": mean_recall,
        "score": harmonic_score(mean_ndcg, mean_recall),
        "n": len(ndcgs),
    }
