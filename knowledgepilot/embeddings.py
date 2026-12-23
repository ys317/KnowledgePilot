"""Deterministic offline hashing vectorizer with optional remote embedding hook."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Callable

from .textproc import tokenize


class HashingVectorizer:
    """Feature-hashing bag-of-bigrams/word vectors; no external model download needed."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.embed_calls = 0

    def _features(self, text: str) -> Counter[int]:
        cnt: Counter[int] = Counter()
        for tok in tokenize(text):
            if len(tok) >= 2:
                weight = 1.0
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest, "little") % self.dim
                sign = 1.0 if digest[0] % 2 == 0 else -1.0
                cnt[idx] += weight * sign
        return cnt

    def embed(self, text: str) -> dict[int, float]:
        self.embed_calls += 1
        feats = self._features(text)
        vec = {i: (1.0 + math.log(v)) if v > 0 else (1.0 + math.log(-v)) * -1.0 for i, v in feats.items() if v != 0}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: round(v / norm, 6) for i, v in vec.items()}


class RemoteEmbeddingClient:
    """Optional OpenAI-compatible /embeddings adapter; vector serialization left to caller."""

    def __init__(self, url: str, api_key: str, model: str):
        self.url = url
        self.api_key = api_key
        self.model = model


def cosine_sparse(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())
