"""Retrieval abstractions for memory-aware hooks.

Provides:
  - Encoder Protocol: text → L2-normalized embedding vectors
  - Retriever Protocol: (query, corpus, k) → top-k (index, score) pairs
  - FakeEncoder: deterministic hash-based encoder for tests (no model download)
  - CosineRetriever: cosine-similarity baseline using any Encoder
  - SentenceTransformerEncoder: production encoder (BAAI/bge-m3); see below
"""
from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) float32 matrix of L2-normalized embeddings."""
        ...


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, corpus: list[str], k: int) -> list[tuple[int, float]]:
        """Return top-k (corpus_index, score) sorted by score descending."""
        ...


class FakeEncoder:
    """Deterministic test encoder. Hashes each text to a fixed-dim vector via
    SHA-256 bytes. No model download, no network. Produces L2-normalized output."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            h = hashlib.sha256(t.encode("utf-8")).digest()
            for j in range(self.dim):
                out[i, j] = (h[j % len(h)] - 128) / 128.0
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out / norms


class CosineRetriever:
    """Cosine-similarity retriever. Embeds corpus + query via the given encoder,
    computes dot products (L2-normalized → equivalent to cosine), and returns
    top-k results sorted by score descending."""

    def __init__(self, encoder: Encoder):
        self.encoder = encoder

    def retrieve(self, query: str, corpus: list[str], k: int) -> list[tuple[int, float]]:
        if not corpus:
            return []
        all_texts = [query] + list(corpus)
        embeddings = self.encoder.encode(all_texts)
        q_vec = embeddings[0]
        c_vecs = embeddings[1:]
        scores = c_vecs @ q_vec
        top_k = min(k, len(corpus))
        indices = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in indices]
