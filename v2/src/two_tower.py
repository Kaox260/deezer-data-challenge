"""Two-tower retriever (PyTorch): the handoff's `nn`/`nn2` source (scored
0.159 -> 0.183 alone there, their first GPU-dependent component). A neural
analogue to ALS/BPR that can condition on the playlist TITLE as well as
seed tracks, and that generalizes through item CONTENT (official
collaborative_embedding/audio_embedding) instead of pure co-occurrence, so
an item the model never saw in a training playlist still gets a usable
representation from its embeddings alone.

Item tower: ID embedding (frequent items only -- rare items get a shared
"unknown" row, a static form of the handoff's "ID dropout") + a projection
of the official collaborative_embedding (128-d) and audio_embedding
(1024-d) + a popularity-bucket embedding, summed and passed through an MLP.

Query tower: every seed track is encoded by the SAME item tower (shared
weights -- a seed track and a candidate track are the same kind of object),
a title is added as a hashed bag-of-words token, and a small Transformer
encoder attends over [CLS, title, seed_1, ..., seed_L]; the CLS token's
output is the pooled query vector, in the same space as the item tower's.

Training: in-batch sampled softmax over (query, positive item) pairs --
every OTHER item in the batch is an implicit negative. No GPU, no point:
this needs the same volume of (query, candidate) scoring the handoff's own
cross-encoder needed a GPU for.

Deliberately NOT implemented here (see the handoff for the full recipe --
each is a reasonable next refinement once this trains end to end, not a
bug): logQ correction for in-batch negatives' popularity bias, DYNAMIC
(training-time) ID dropout on frequent items, modality dropout between
audio/collaborative embeddings, multi-positive sampling per query.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TITLE_HASH_BUCKETS = 50_000  # hashed bag-of-words vocabulary for titles -- no tokenizer/pretrained model dependency, official title text only
N_POPULARITY_BUCKETS = 20
COLLAB_DIM = 128
AUDIO_DIM = 1024


class TwoTowerConfig:
    def __init__(
        self,
        dim: int = 256,
        n_transformer_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
        min_id_freq: int = 20,   # items seen fewer times than this share the "unknown" ID row (index 0)
        max_seed_len: int = 50,
        device: str | None = None,
    ) -> None:
        self.dim = dim
        self.n_transformer_layers = n_transformer_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.min_id_freq = min_id_freq
        self.max_seed_len = max_seed_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")


def hash_title(title: str | None, n_buckets: int = TITLE_HASH_BUCKETS) -> list[int]:
    """Hashed bag-of-words: Python's hash (stable within one process) mod
    n_buckets per lowercased word. Cruder than a real tokenizer, but needs
    zero extra dependencies/pretraining -- a reasonable first pass; a
    wordpiece/sentencepiece tokenizer is a documented upgrade, not a
    requirement to get this training."""
    if not title:
        return []
    return [hash(w) % n_buckets for w in title.lower().split()]


def popularity_bucket(popularity_rank: float, max_rank: float, n_buckets: int = N_POPULARITY_BUCKETS) -> int:
    """popularity_rank is ASCENDING-bad (src/candidates.py's PopularityModel)
    -- bucket on a log scale of (max_rank - rank + 1) so bucket 0 is always
    the least popular, matching the embedding table's natural ordering."""
    if max_rank <= 0:
        return 0
    inverted = max(0.0, max_rank - popularity_rank + 1.0)
    frac = np.log1p(inverted) / np.log1p(max_rank)
    return min(n_buckets - 1, int(frac * n_buckets))


class ItemTower(nn.Module):
    def __init__(self, n_ids: int, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        # index 0 reserved for "rare item, no ID embedding" (static ID dropout)
        self.id_emb = nn.Embedding(n_ids + 1, config.dim, padding_idx=0)
        self.collab_proj = nn.Linear(COLLAB_DIM, config.dim)
        self.audio_proj = nn.Linear(AUDIO_DIM, config.dim)
        self.popularity_emb = nn.Embedding(N_POPULARITY_BUCKETS, config.dim)
        self.out = nn.Sequential(
            nn.Linear(config.dim * 4, config.dim * 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim * 2, config.dim),
        )

    def forward(
        self,
        item_ids: torch.Tensor,       # LongTensor [N] (0 = rare/unknown item)
        collab_vecs: torch.Tensor,    # FloatTensor [N, 128] (zeros when missing)
        audio_vecs: torch.Tensor,     # FloatTensor [N, 1024] (zeros when missing)
        popularity_buckets: torch.Tensor,  # LongTensor [N]
    ) -> torch.Tensor:
        parts = [
            self.id_emb(item_ids),
            self.collab_proj(collab_vecs),
            self.audio_proj(audio_vecs),
            self.popularity_emb(popularity_buckets),
        ]
        return self.out(torch.cat(parts, dim=-1))


class QueryTower(nn.Module):
    def __init__(self, item_tower: ItemTower, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.item_tower = item_tower  # SHARED weights: a seed track is encoded the same way a candidate is
        self.title_emb = nn.EmbeddingBag(TITLE_HASH_BUCKETS, config.dim, mode="mean")
        self.cls = nn.Parameter(torch.zeros(1, 1, config.dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.dim, nhead=config.n_heads, dim_feedforward=config.dim * 4,
            dropout=config.dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_transformer_layers)

    def forward(
        self,
        seed_item_ids: torch.Tensor,      # [B, L] padded with 0
        seed_collab: torch.Tensor,        # [B, L, 128]
        seed_audio: torch.Tensor,         # [B, L, 1024]
        seed_popularity: torch.Tensor,    # [B, L]
        seed_mask: torch.Tensor,          # BoolTensor [B, L], True = real seed (not padding)
        title_hashes: torch.Tensor,       # nn.EmbeddingBag's flat `input` tensor
        title_offsets: torch.Tensor,      # nn.EmbeddingBag's `offsets` tensor
    ) -> torch.Tensor:
        B, L = seed_item_ids.shape
        seed_vecs = self.item_tower(
            seed_item_ids.reshape(-1), seed_collab.reshape(-1, COLLAB_DIM),
            seed_audio.reshape(-1, AUDIO_DIM), seed_popularity.reshape(-1),
        ).reshape(B, L, -1)

        title_vec = self.title_emb(title_hashes, title_offsets).unsqueeze(1)  # [B, 1, dim]
        cls = self.cls.expand(B, -1, -1)
        tokens = torch.cat([cls, title_vec, seed_vecs], dim=1)  # [B, 2+L, dim]

        pad = torch.zeros(B, 2, dtype=torch.bool, device=seed_mask.device)
        key_padding_mask = ~torch.cat([pad, seed_mask], dim=1)  # True = PAD, for nn.Transformer

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        return encoded[:, 0, :]  # pooled query vector = the CLS token's output


def sampled_softmax_loss(query_vecs: torch.Tensor, item_vecs: torch.Tensor) -> torch.Tensor:
    """In-batch negatives: row i's query should score highest against row
    i's positive item; every other row's item in the batch is an implicit
    negative. Biased toward popular items as negatives (no logQ correction
    -- see the module docstring); a documented simplification, not a bug."""
    logits = query_vecs @ item_vecs.T  # [B, B]
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def build_training_examples(
    playlists_tuples: list[tuple[str, str | None, list[str]]],
    n_examples: int,
    rng: random.Random,
) -> list[tuple[list[str], str | None, str]]:
    """Samples (seed_tracks, title, positive_track) triples for training,
    reusing src/scenarios.py's own masking (so training sees the same
    seed/title distribution as evaluation): pick a random scenario, build a
    masked case, sample one track from its truth set as this step's single
    positive (multi-positive sampling per the handoff is a documented
    follow-up, not done here)."""
    from src.scenarios import SCENARIOS, build_case

    examples: list[tuple[list[str], str | None, str]] = []
    scenario_names = list(SCENARIOS)
    shuffled = playlists_tuples[:]
    rng.shuffle(shuffled)
    for playlist_id, title, tracks in shuffled:
        if len(examples) >= n_examples:
            break
        scenario = rng.choice(scenario_names)
        case = build_case(scenario, playlist_id, title, tracks, rng)
        if case is None:
            continue
        positive = rng.choice(sorted(case.truth))
        examples.append((case.seed_tracks, case.title, positive))
    return examples


class TwoTowerRetriever:
    """Inference-time wrapper: precomputes every known item's vector once
    (item tower forward pass, batched), then recommend_scored() is a single
    query-tower forward pass + a dot product against the precomputed matrix
    -- the same efficient top-k trick as src/candidates.py's FAISS/ALS/BPR
    models, so this plugs into src/fusion.py exactly like any other
    retriever."""

    def __init__(
        self,
        item_tower: ItemTower,
        query_tower: QueryTower,
        item_ids: list[str],
        item_vectors: torch.Tensor,  # precomputed [N, dim], see precompute_item_vectors
        config: TwoTowerConfig,
    ) -> None:
        self.item_tower = item_tower
        self.query_tower = query_tower
        self.item_ids = item_ids
        self.id_to_idx = {item_id: i for i, item_id in enumerate(item_ids)}
        self.item_vectors = item_vectors  # stays on config.device
        self.config = config

    def recommend_scored(
        self, seed_tracks: list[str], title: str | None = None, k: int = 50
    ) -> list[tuple[str, float]]:
        device = self.config.device
        seeds = [t for t in seed_tracks if t in self.id_to_idx][: self.config.max_seed_len]
        if not seeds:
            return []

        seed_idx = torch.tensor([[self.id_to_idx[t] for t in seeds]], dtype=torch.long)
        L = seed_idx.shape[1]
        seed_mask = torch.ones(1, L, dtype=torch.bool)

        # The precomputed item_vectors already fold in id/collab/audio/pop --
        # re-deriving those same four inputs per seed here (instead of
        # reusing item_vectors) would need the raw features again, which
        # this wrapper does not keep; train_two_tower's loop builds seed
        # features directly from the batch instead. For a seed set already
        # in the precomputed table, index into it and feed those as a
        # length-1 "already encoded" pseudo-sequence through just the
        # transformer, bypassing the item tower.
        seed_vecs = self.item_vectors[seed_idx.reshape(-1).to(device)].reshape(1, L, -1).to(device)
        title_hashes_list = hash_title(title)
        if title_hashes_list:
            title_hashes = torch.tensor(title_hashes_list, dtype=torch.long, device=device)
        else:
            title_hashes = torch.zeros(1, dtype=torch.long, device=device)
        title_offsets = torch.zeros(1, dtype=torch.long, device=device)

        with torch.no_grad():
            title_vec = self.query_tower.title_emb(title_hashes, title_offsets).unsqueeze(1)
            cls = self.query_tower.cls.expand(1, -1, -1)
            tokens = torch.cat([cls, title_vec, seed_vecs], dim=1)
            pad = torch.zeros(1, 2, dtype=torch.bool, device=device)
            key_padding_mask = ~torch.cat([pad, seed_mask.to(device)], dim=1)
            encoded = self.query_tower.transformer(tokens, src_key_padding_mask=key_padding_mask)
            query_vec = encoded[:, 0, :]  # [1, dim]

            scores = (self.item_vectors @ query_vec.T).squeeze(1)  # [N]

        exclude_idx = {self.id_to_idx[t] for t in seeds}
        n_fetch = min(scores.numel(), k + len(exclude_idx) + 10)
        top_vals, top_idx = torch.topk(scores, n_fetch)
        ranked = [
            (self.item_ids[i], float(v))
            for v, i in zip(top_vals.tolist(), top_idx.tolist())
            if i not in exclude_idx
        ]
        return ranked[:k]
