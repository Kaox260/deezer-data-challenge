"""Local LLM judge via Ollama. Used only on title-bearing scenario buckets,
where a free-text playlist title carries signal that pure co-occurrence/embedding
retrieval can't use. Scores each candidate list's thematic fit 1-10; the simple
rule in ensemble.py just picks the higher score.
"""
from __future__ import annotations

import re

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5-coder:3b"
NEUTRAL_SCORE = 5.0

# Prompt-engineering choices here follow Anthropic's prompt engineering
# guide: an explicit role, the task broken into a stated rubric (so "7"
# means the same thing across calls instead of each call inventing its own
# scale -- the actual source of judge noise we saw before this rewrite),
# content delimited with XML-style tags so a 3B local model doesn't conflate
# the title with the track list, and an output format constrained down to
# "digit only" since this score feeds judge_classifier.py as a numeric
# feature and any stray text breaks the regex parse in _parse_score below.
PROMPT_TEMPLATE = """Tu es un critique musical qui evalue si une liste de morceaux \
correspond au theme d'une playlist.

<titre_playlist>{title}</titre_playlist>

<morceaux_proposes>
{tracks}
</morceaux_proposes>

Evalue l'adequation thematique des morceaux proposes au titre de la playlist \
(genre musical, ambiance, epoque, langue, contexte d'usage evoque par le titre).

Bareme strict :
- 1-3 : aucun rapport thematique perceptible avec le titre
- 4-6 : rapport partiel ou ambigu (un seul critere correspond : genre OU ambiance OU langue)
- 7-8 : correspondance nette sur plusieurs criteres
- 9-10 : correspondance quasi parfaite sur tous les criteres

Reponds avec UN SEUL chiffre entier de 1 a 10, sans aucun autre mot ni ponctuation."""


def _format_tracks(tracks_meta: list[tuple[str, str]]) -> str:
    return "\n".join(f"- {title} ({artist})" for title, artist in tracks_meta)


def _parse_score(text: str) -> float:
    match = re.search(r"\d+(\.\d+)?", text)
    if not match:
        return NEUTRAL_SCORE
    value = float(match.group())
    return max(1.0, min(10.0, value))


def score_fit(
    title: str,
    tracks_meta: list[tuple[str, str]],
    model: str = DEFAULT_MODEL,
    timeout: float = 30.0,
) -> float:
    """tracks_meta: list of (song_title, artist_name) for the top ~10 candidates.
    Returns a 1-10 fit score, or NEUTRAL_SCORE if Ollama is unreachable/unparseable."""
    if not title or not tracks_meta:
        return NEUTRAL_SCORE

    prompt = PROMPT_TEMPLATE.format(title=title, tracks=_format_tracks(tracks_meta))
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},  # deterministic score: used as a judge_classifier feature
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return _parse_score(resp.json().get("response", ""))
    except (requests.RequestException, ValueError):
        return NEUTRAL_SCORE


def judge(
    title: str,
    tracks_meta_a: list[tuple[str, str]],
    tracks_meta_b: list[tuple[str, str]],
    model: str = DEFAULT_MODEL,
) -> dict:
    score_a = score_fit(title, tracks_meta_a, model)
    score_b = score_fit(title, tracks_meta_b, model)
    return {"score_a": score_a, "score_b": score_b}
