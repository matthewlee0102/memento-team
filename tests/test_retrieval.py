import numpy as np
import pytest

from worker.retrieval import CosineRetriever, FakeEncoder


def test_cosine_retriever_returns_top_k_sorted():
    enc = FakeEncoder(dim=16)
    ret = CosineRetriever(encoder=enc)
    corpus = ["alpha bravo", "charlie delta", "alpha alpha"]
    results = ret.retrieve(query="alpha", corpus=corpus, k=2)
    assert len(results) == 2
    assert results[0][1] >= results[1][1]
    assert all(0 <= idx < len(corpus) for idx, _ in results)


def test_cosine_retriever_k_larger_than_corpus():
    enc = FakeEncoder(dim=16)
    ret = CosineRetriever(encoder=enc)
    corpus = ["only one"]
    results = ret.retrieve(query="anything", corpus=corpus, k=5)
    assert len(results) == 1


def test_cosine_retriever_empty_corpus():
    enc = FakeEncoder(dim=16)
    ret = CosineRetriever(encoder=enc)
    results = ret.retrieve(query="hello", corpus=[], k=3)
    assert results == []


def test_fake_encoder_deterministic():
    enc = FakeEncoder(dim=16)
    v1 = enc.encode(["hello world"])
    v2 = enc.encode(["hello world"])
    np.testing.assert_array_equal(v1, v2)
    norms = np.linalg.norm(v1, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
