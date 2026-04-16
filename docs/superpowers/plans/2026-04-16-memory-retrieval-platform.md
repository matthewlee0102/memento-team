# Memory Retrieval Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a swappable retrieval abstraction (Encoder + Retriever Protocols) with a cosine-similarity baseline, plus two hook factories that inject top-K relevant workboard/scratch entries into worker prompts via the milestone-3 hook composition system.

**Architecture:** `worker/retrieval.py` defines two Protocols (`Encoder`, `Retriever`) and three implementations (`FakeEncoder` for tests, `SentenceTransformerEncoder` for production with BAAI/bge-m3, `CosineRetriever` for cosine top-K). Two new hook factories in `worker/hooks.py` (`inject_workboard_top_k`, `inject_scratch_top_k`) split markdown memory by H2 section, call the retriever, and inject filtered results into the system message. All tests use `FakeEncoder` — no model downloads in CI.

**Tech Stack:** Python 3.10+, `numpy` (already in deps), `sentence-transformers` (already in deps), `pytest`.

**Reference spec:** [`docs/superpowers/specs/2026-04-15-memory-retrieval-platform-design.md`](../specs/2026-04-15-memory-retrieval-platform-design.md)

---

## File Structure

```
worker/
  retrieval.py           # NEW — Encoder, Retriever, FakeEncoder, SentenceTransformerEncoder, CosineRetriever
  hooks.py               # MODIFY — add inject_workboard_top_k + inject_scratch_top_k + _default_query_fn + _split_md_sections

tests/
  test_retrieval.py      # NEW — 4 tests for retriever + encoder
  test_retrieval_hooks.py # NEW — 4 tests for hook factories
```

6 tasks total. Tight scope — two files created, one modified.

---

## Task 1: `FakeEncoder` + `CosineRetriever` + tests

**Files:**
- Create: `worker/retrieval.py` (partial — FakeEncoder + CosineRetriever only; SentenceTransformerEncoder in Task 2)
- Create: `tests/test_retrieval.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_retrieval.py`:

```python
import numpy as np
import pytest

from worker.retrieval import CosineRetriever, FakeEncoder


def test_cosine_retriever_returns_top_k_sorted():
    enc = FakeEncoder(dim=16)
    ret = CosineRetriever(encoder=enc)
    corpus = ["alpha bravo", "charlie delta", "alpha alpha"]
    results = ret.retrieve(query="alpha", corpus=corpus, k=2)
    assert len(results) == 2
    # Scores descending
    assert results[0][1] >= results[1][1]
    # Indices are valid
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
    # L2-normalized
    norms = np.linalg.norm(v1, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_retrieval.py -v`

- [ ] **Step 3: Implement `worker/retrieval.py`**

```python
"""Retrieval abstractions for memory-aware hooks.

Provides:
  - Encoder Protocol: text → L2-normalized embedding vectors
  - Retriever Protocol: (query, corpus, k) → top-k (index, score) pairs
  - FakeEncoder: deterministic hash-based encoder for tests (no model download)
  - CosineRetriever: cosine-similarity baseline using any Encoder
  - SentenceTransformerEncoder: production encoder (BAAI/bge-m3); added in Task 2
"""
from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np


# ── Protocols ────────────────────────────────────────────────────────────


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


# ── FakeEncoder ──────────────────────────────────────────────────────────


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


# ── CosineRetriever ──────────────────────────────────────────────────────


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
        q_vec = embeddings[0]           # (D,)
        c_vecs = embeddings[1:]         # (N, D)
        scores = c_vecs @ q_vec         # (N,) — cosine sim (both L2-normed)
        top_k = min(k, len(corpus))
        indices = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in indices]
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_retrieval.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/retrieval.py tests/test_retrieval.py
git commit -m "feat(retrieval): Encoder/Retriever protocols, FakeEncoder, CosineRetriever"
```

---

## Task 2: `SentenceTransformerEncoder` with content-hash cache

**Files:**
- Modify: `worker/retrieval.py` (append class)
- Modify: `tests/test_retrieval.py` (append 1 cache test)

- [ ] **Step 1: Write the cache-hit test**

Append to `tests/test_retrieval.py`:

```python
from unittest import mock


def test_sentence_transformer_encoder_caches_by_content():
    """The encoder must not re-encode identical texts. We mock the underlying model
    to verify the real encode path is called only once for the same input."""
    from worker.retrieval import SentenceTransformerEncoder

    fake_model = mock.MagicMock()
    fake_model.encode.return_value = np.random.randn(1, 8).astype(np.float32)

    enc = SentenceTransformerEncoder.__new__(SentenceTransformerEncoder)
    enc._model = fake_model
    enc._cache = {}
    enc._dim = 8

    # First call — cache miss, model.encode called
    enc.encode(["hello"])
    assert fake_model.encode.call_count == 1

    # Second call same text — cache hit, model.encode NOT called again
    enc.encode(["hello"])
    assert fake_model.encode.call_count == 1

    # Different text — cache miss
    enc.encode(["world"])
    assert fake_model.encode.call_count == 2
```

- [ ] **Step 2: Run — expect ImportError or AttributeError**

Run: `uv run pytest tests/test_retrieval.py::test_sentence_transformer_encoder_caches_by_content -v`

- [ ] **Step 3: Append `SentenceTransformerEncoder` to `worker/retrieval.py`**

```python
# ── SentenceTransformerEncoder ───────────────────────────────────────────


class SentenceTransformerEncoder:
    """Production encoder wrapping sentence-transformers. Lazy-loads the model
    on first `encode()` call. Caches embeddings by content hash (SHA-256) so
    identical texts are never re-encoded within the same instance lifetime.

    Default model: BAAI/bge-m3 (2.3 GB, strong on Chinese + English, consistent
    with legacy Memento-S semantic router).
    """

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model_name = model_name
        self._model = None  # lazy
        self._cache: dict[bytes, np.ndarray] = {}
        self._dim: int | None = None

    def _load_model(self):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self._model_name)
        probe = self._model.encode(["probe"], normalize_embeddings=True)
        self._dim = probe.shape[1]

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None and not hasattr(self, "_dim") or self._dim is None:
            if self._model is None:
                self._load_model()

        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, t in enumerate(texts):
            key = hashlib.sha256(t.encode("utf-8")).digest()
            if key in self._cache:
                out[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(t)

        if uncached_texts:
            vecs = self._model.encode(uncached_texts, normalize_embeddings=True)
            if not isinstance(vecs, np.ndarray):
                vecs = np.array(vecs, dtype=np.float32)
            for j, idx in enumerate(uncached_indices):
                key = hashlib.sha256(uncached_texts[j].encode("utf-8")).digest()
                self._cache[key] = vecs[j]
                out[idx] = vecs[j]

        return out
```

- [ ] **Step 4: Run all retrieval tests**

Run: `uv run pytest tests/test_retrieval.py -v`
Expected: 5 passed (4 existing + 1 cache test).

- [ ] **Step 5: Full suite**

Run: `uv run pytest -q`
Expected: 80 passed (75 prior + 5 new).

- [ ] **Step 6: Commit**

```bash
git add worker/retrieval.py tests/test_retrieval.py
git commit -m "feat(retrieval): SentenceTransformerEncoder with content-hash cache"
```

---

## Task 3: Markdown section splitter + default query function

**Files:**
- Modify: `worker/hooks.py` (add 2 internal helpers)

These are prerequisites for the hook factories in Task 4. No tests for these private helpers — they'll be exercised through the hook tests.

- [ ] **Step 1: Read current `worker/hooks.py` to find append location**

Run: `cat worker/hooks.py | tail -20`

- [ ] **Step 2: Append helpers at the bottom of `worker/hooks.py`**

```python
# ── Retrieval helpers ────────────────────────────────────────────────────

import re as _re


def _split_md_sections(text: str) -> list[str]:
    """Split a markdown text on H2 headers (`## <name>`), returning each section
    as a single string INCLUDING its header. Empty sections are skipped."""
    parts = _re.split(r"(?m)^(?=## )", text)
    return [p.strip() for p in parts if p.strip()]


def _default_query_fn(messages: list[dict], info: "StepInfo") -> str:
    """Return the content of the last user message, or falling back to the last
    message of any role. Used as the default query for retrieval hooks."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    if messages:
        return messages[-1].get("content", "")
    return ""
```

- [ ] **Step 3: Quick import smoke**

Run: `uv run python -c "from worker.hooks import _split_md_sections, _default_query_fn; print('ok')"`
Expected: `ok`

- [ ] **Step 4: Commit**

```bash
git add worker/hooks.py
git commit -m "feat(hooks): _split_md_sections + _default_query_fn helpers for retrieval"
```

---

## Task 4: `inject_workboard_top_k` + `inject_scratch_top_k` hook factories + tests

**Files:**
- Modify: `worker/hooks.py` (append 2 factories)
- Create: `tests/test_retrieval_hooks.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_retrieval_hooks.py`:

```python
from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.hooks import (
    StepInfo,
    inject_workboard_top_k,
    inject_scratch_top_k,
)
from worker.retrieval import CosineRetriever, FakeEncoder


def _msgs(system="you are an agent", user="find relevant info"):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def test_inject_workboard_top_k_adds_relevant_sections(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "action=5 (alpha task)")
    wb.append("agent_1", "action=3 (beta task)")
    wb.append("agent_2", "action=7 (alpha related)")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_workboard_top_k(wb, retriever, k=2)
    msgs = hook(_msgs(user="alpha task query"), StepInfo(step_idx=0))

    # System message should now contain "Relevant peer commits" block
    sys_content = msgs[0]["content"]
    assert "Relevant peer commits" in sys_content
    # Exactly k=2 sections injected (not all 3)
    assert sys_content.count("## agent_") == 2


def test_inject_workboard_top_k_empty_workboard_is_noop(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_workboard_top_k(wb, retriever, k=3)
    msgs_in = _msgs()
    msgs_out = hook(msgs_in, StepInfo(step_idx=0))
    assert msgs_out == msgs_in


def test_inject_workboard_top_k_custom_query_fn(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("section_a", "content a")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    custom_query = lambda msgs, info: "always this query"
    hook = inject_workboard_top_k(wb, retriever, k=1, query_fn=custom_query)
    msgs = hook(_msgs(), StepInfo(step_idx=0))
    assert "Relevant peer commits" in msgs[0]["content"]


def test_inject_scratch_top_k_adds_relevant_notes(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "sc.md", persistent=True)
    sc.append("step 0", "I overshot tau by +1")
    sc.append("step 1", "I matched tau perfectly")
    sc.append("step 2", "unrelated weather note")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_scratch_top_k(sc, retriever, k=2)
    msgs = hook(_msgs(user="what was my tau deviation"), StepInfo(step_idx=0))

    sys_content = msgs[0]["content"]
    assert "Relevant notes" in sys_content
    assert sys_content.count("## step") == 2
```

- [ ] **Step 2: Run — expect ImportError**

Run: `uv run pytest tests/test_retrieval_hooks.py -v`

- [ ] **Step 3: Append the 2 hook factories to `worker/hooks.py`**

```python
# ── Retrieval hook factories ─────────────────────────────────────────────

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from worker.retrieval import Retriever


def inject_workboard_top_k(
    workboard: MemoryPort,
    retriever: "Retriever",
    k: int = 5,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Pre-hook: read workboard, split by H2 section, retrieve top-k most
    relevant to the query, inject as a 'Relevant peer commits:' block into the
    system message. Default query_fn = last user message content."""
    _qfn = query_fn or _default_query_fn

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = workboard.read().strip()
        if not text:
            return messages
        sections = _split_md_sections(text)
        if not sections:
            return messages
        query = _qfn(messages, info)
        results = retriever.retrieve(query=query, corpus=sections, k=k)
        if not results:
            return messages
        top_sections = [sections[idx] for idx, _ in results]
        block = "Relevant peer commits:\n" + "\n".join(top_sections)
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\n{block}"
        else:
            out.insert(0, {"role": "system", "content": block})
        return out

    return hook


def inject_scratch_top_k(
    scratch: MemoryPort,
    retriever: "Retriever",
    k: int = 3,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Pre-hook: read agent scratch, split by H2 section, retrieve top-k most
    relevant to the query, inject as a 'Relevant notes:' block into the system
    message. Same shape as inject_workboard_top_k but targets per-agent memory."""
    _qfn = query_fn or _default_query_fn

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = scratch.read().strip()
        if not text:
            return messages
        sections = _split_md_sections(text)
        if not sections:
            return messages
        query = _qfn(messages, info)
        results = retriever.retrieve(query=query, corpus=sections, k=k)
        if not results:
            return messages
        top_sections = [sections[idx] for idx, _ in results]
        block = "Relevant notes:\n" + "\n".join(top_sections)
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\n{block}"
        else:
            out.insert(0, {"role": "system", "content": block})
        return out

    return hook
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_retrieval_hooks.py -v`
Expected: 4 passed.

- [ ] **Step 5: Full suite**

Run: `uv run pytest -q`
Expected: 84 passed (80 from Tasks 1–2 + 4 new).

- [ ] **Step 6: Commit**

```bash
git add worker/hooks.py tests/test_retrieval_hooks.py
git commit -m "feat(hooks): inject_workboard_top_k + inject_scratch_top_k retrieval hooks"
```

---

## Task 5: Full suite gate + import smoke

- [ ] **Step 1: Full suite**

Run: `uv run pytest -v`
Expected: 84 passed.

- [ ] **Step 2: Import smoke — verify the full retrieval stack imports cleanly**

```bash
uv run python -c "
from worker.retrieval import Encoder, Retriever, FakeEncoder, CosineRetriever, SentenceTransformerEncoder
from worker.hooks import inject_workboard_top_k, inject_scratch_top_k
print('Protocols:', Encoder, Retriever)
print('Impls:', FakeEncoder, CosineRetriever, SentenceTransformerEncoder)
print('Hooks:', inject_workboard_top_k, inject_scratch_top_k)
print('all ok')
"
```

Expected: no ImportError, `all ok` printed.

- [ ] **Step 3: If any failure, fix before proceeding.**

---

## Task 6: CLAUDE.md update + commit

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Append milestone-4 section to CLAUDE.md**

Find the end of the "Milestone 3 infrastructure" section and append after it:

```markdown

### Milestone 4: Memory retrieval platform

`worker/retrieval.py` provides swappable retrieval for memory-aware hooks:

- **`Encoder` Protocol** — `encode(texts) → (N, D) L2-normalized matrix`. Implementations: `SentenceTransformerEncoder` (default: BAAI/bge-m3, lazy-loaded, content-hash cached) and `FakeEncoder` (deterministic SHA-256 hash-based, for tests).
- **`Retriever` Protocol** — `retrieve(query, corpus, k) → [(index, score)]`. Implementation: `CosineRetriever(encoder)` — cosine-similarity baseline.
- **Two hook factories** in `worker/hooks.py`: `inject_workboard_top_k(wb, retriever, k)` and `inject_scratch_top_k(scratch, retriever, k)`. Both split markdown by H2 section, retrieve top-K relevant to the current task, and inject into the system message.

Usage:
```python
from worker.retrieval import CosineRetriever, SentenceTransformerEncoder
from worker.hooks import inject_workboard_top_k

retriever = CosineRetriever(encoder=SentenceTransformerEncoder())
Worker(agent=ReactAgent(pre_step_hooks=[inject_workboard_top_k(wb, retriever, k=5)]), ...)
```

To add a new retrieval algorithm: implement `Retriever.retrieve(query, corpus, k)` and pass your instance to the hook factory. No other code changes needed.

Spec: `docs/superpowers/specs/2026-04-15-memory-retrieval-platform-design.md`
Plan: `docs/superpowers/plans/2026-04-16-memory-retrieval-platform.md`
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note milestone-4 memory retrieval platform in CLAUDE.md"
```

---

## Final Acceptance

1. `uv run pytest -v` — 84 tests pass (75 prior + 4 retriever + 1 cache + 4 hooks).
2. Full import smoke succeeds (`Encoder`, `Retriever`, `FakeEncoder`, `CosineRetriever`, `SentenceTransformerEncoder`, `inject_workboard_top_k`, `inject_scratch_top_k`).
3. All 75 pre-milestone-4 tests pass unchanged (back-compat).
4. GS smoke (`scripts/gs_smoke.py`) runs identically (retrieval hooks are opt-in, not injected by default).
5. `FakeEncoder` produces deterministic, L2-normalized output (unit-tested).
6. `SentenceTransformerEncoder` content-hash cache verified via mock (no real model in CI).

## Out of Scope

- BM25 / hybrid retrievers (plug in as new `Retriever` impl later).
- Compression / summarization hooks.
- Retrieval for `orch_log` (orchestrator domain; strategy parses it with regex).
- Benchmark harness / retrieval quality metrics.
- Disk-persisted embedding cache.
