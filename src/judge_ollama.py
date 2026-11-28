"""Local LLM judge via Ollama. Used only on title-bearing scenario buckets,
where a free-text playlist title carries signal that pure co-occurrence/embedding
retrieval can't use. Scores each candidate list's thematic fit 1-10; the simple
rule in ensemble.py just picks the higher score.
"""
from __future__ import annotations

import re

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:latest"
NEUTRAL_SCORE = 5.0

PROMPT_TEMPLATE = """Tu es un expert en playlists musicales. Voici une playlist \
dont le titre est : "{title}"

Voici une liste de morceaux proposes pour completer cette playlist :
{tracks}

Sur une echelle de 1 a 10, a quel point ces morceaux correspondent-ils \
thematiquement au titre de la playlist (genre, ambiance, epoque, langue) ?
Reponds uniquement avec un nombre entier de 1 a 10, rien d'autre."""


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
            json={"model": model, "prompt": prompt, "stream": False},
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
