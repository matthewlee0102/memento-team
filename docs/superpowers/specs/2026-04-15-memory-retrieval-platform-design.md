# Memory Retrieval Platform — Design

**Date:** 2026-04-15
**Branch:** `game` (continues milestones 1–3)
**Depends on:** milestone 3 (branch state at commit `d7a51f9` or later).
**Status:** Design pending user review.

## Goal

Turn the milestone-3 hook composition infrastructure into a **research platform for memory retrieval algorithms**. The first deliverable is a baseline (cosine similarity) + two plug-in hooks (workboard top-K, scratch top-K), structured so that future retrievers (BM25, hybrid, compression, diff-inject) slot in as new classes without touching hook code.

By the end of this milestone the user should be able to:

```python
retriever = CosineRetriever(encoder=SentenceTransformerEncoder())
worker = Worker(
    agent=ReactAgent(
        llm=...,
        pre_step_hooks=[
            inject_workboard_top_k(workboard, retriever, k=5),
            inject_scratch_top_k(scratch, retriever, k=3),
        ],
    ),
    ...
)
```

and swap `CosineRetriever` for any future `Retriever` implementation without editing the hook factories or the Worker.

## Non-Goals

- **No benchmark harness.** Retrieval quality metrics (recall@K, MRR) are not computed in this milestone. Retrievers are exercised in unit tests and in GS smoke; quality evaluation belongs in a future benchmark milestone.
- **No compression / summarization hooks.** "Inject top-K relevant entries" is the first strategy; alternatives like LLM summarization or diff-inject are reserved for future milestones (they can be added as new `Retriever` impls or new hooks that compose with retrieval).
- **No retrieval for `orch_log`.** The orch log is the orchestrator's domain and strategy already parses it with regex. Workboard + per-agent scratch are the lower-level targets.
- **No learned / fine-tuned retrievers.** Pure off-the-shelf embeddings this milestone.

## Architecture

Three new abstractions, each a single-responsibility Protocol:

```
Encoder        Retriever           PreStepHook (reused from milestone 3)
   │               │                           │
   │               │               inject_workboard_top_k(workboard, retriever, k)
   ▼               ▼               inject_scratch_top_k(scratch, retriever, k)
 embeds         retrieves
 text →          indices
 vectors        + scores
```

```python
# worker/retrieval.py

class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) float32 matrix of L2-normalized embeddings."""

class Retriever(Protocol):
    def retrieve(self, query: str, corpus: list[str], k: int) -> list[tuple[int, float]]:
        """Return top-k (corpus_index, score) sorted by score descending.
        Implementations are expected to be stateless beyond any internal caches."""
```

Three concrete implementations ship in milestone 4:

| Class | Purpose |
|---|---|
| `SentenceTransformerEncoder(model_name="BAAI/bge-m3")` | Default production encoder. Lazy-loads the model on first call. Caches embeddings by content hash. |
| `FakeEncoder(dim=16)` | Deterministic test encoder. Hashes each text to a fixed-dim `float32` vector (derived from SHA-256 bytes). No network, no model download. |
| `CosineRetriever(encoder: Encoder)` | Cosine-similarity retriever. Embeds corpus once (via encoder), computes dot-product (L2-normalized → equivalent to cosine), argsort, returns top-k. |

### Caching

`SentenceTransformerEncoder` holds a `dict[bytes, np.ndarray]` keyed by `hashlib.sha256(text.encode()).digest()`. First `encode([text])` call populates the cache; subsequent calls short-circuit. The cache is instance-local (not persisted to disk in this milestone — future work if needed).

`CosineRetriever` does not add its own cache above the encoder's; it trusts the encoder to be the caching layer. This keeps the contract clean (retriever = math, encoder = embedding).

### Default encoder choice

`BAAI/bge-m3` is the default:
- 2.3GB checkpoint but already cached locally under `~/.cache/huggingface/` for any user who's run the legacy Memento-S semantic router.
- Strong on Chinese + English (matches the project's bilingual nature).
- Consistent with `Memento-S/core/router.py`'s existing choice — no duplicate model downloads.

`SentenceTransformerEncoder()` with no argument uses `BAAI/bge-m3`. Users who want a lighter model pass the name explicitly, e.g. `SentenceTransformerEncoder("sentence-transformers/all-MiniLM-L6-v2")`.

## Hook factories

Two new factories in `worker/hooks.py`. Both are `PreStepHook`s that read their source memory, compute top-K, and append "Relevant memory:" block to the system message.

```python
def inject_workboard_top_k(
    workboard: MemoryPort,
    retriever: Retriever,
    k: int = 5,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Read workboard, split by H2 section, retrieve top-k relevant to the query,
    inject as a 'Relevant peer commits:' block. Default query_fn returns the last
    user message's content."""


def inject_scratch_top_k(
    scratch: MemoryPort,
    retriever: Retriever,
    k: int = 3,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Same shape but targets the agent's scratch (per-agent memory).
    Useful when scratch accumulates many rounds of notes and the agent only
    wants the most relevant ones for the current step."""
```

### Default `query_fn`

```python
def _default_query_fn(messages: list[dict], info: StepInfo) -> str:
    """Concatenate the content of the last user message(s). Falls back to the
    last assistant-authored message on the rare 'no user message' path."""
```

Users can override with a custom callable for task-specific query construction (e.g., append the current scratch summary to the query).

### Corpus splitting (workboard / scratch)

Both memories are markdown with H2 sections. The hook splits on `^## ` and builds the corpus as `[f"## {name}\n{body}" for name, body in sections]`. Headers are included so the LLM sees who wrote what when the top-K is injected.

Empty corpus → no-op (hook passes messages through unchanged).

## Test strategy

All tests use `FakeEncoder` — no network, no model download. Two-line recipe:

```python
class FakeEncoder:
    def __init__(self, dim=16):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            h = hashlib.sha256(t.encode()).digest()
            for j in range(self.dim):
                out[i, j] = (h[j % len(h)] - 128) / 128.0
        # L2-normalize
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out / norms
```

This gives reproducible, deterministic vectors so tests can assert exact orderings.

Tests (≥ 7):

1. `CosineRetriever` returns top-k sorted by score descending.
2. `CosineRetriever` handles `k > len(corpus)` (returns min(k, len) items, no IndexError).
3. `CosineRetriever` on empty corpus returns `[]`.
4. `SentenceTransformerEncoder` content-hash cache hit (call `encode(["hi"])` twice, assert underlying model called once) — uses `mock.patch` to avoid real model.
5. `inject_workboard_top_k` injects exactly top-K section headers into system message.
6. `inject_workboard_top_k` on empty workboard is no-op.
7. `inject_workboard_top_k` respects custom `query_fn`.
8. `inject_scratch_top_k` symmetric test (just one — code path is identical).

## Acceptance

1. All 71 existing tests pass unchanged (milestone 3 surface is untouched).
2. ≥ 7 new tests pass using `FakeEncoder` (no network dependency in CI).
3. `uv run python -c "from worker.retrieval import CosineRetriever, SentenceTransformerEncoder; ..."` import check succeeds on a machine that has `sentence-transformers` installed (already in root pyproject).
4. GS smoke continues to work byte-identically when retrieval hooks are NOT used (default behavior unchanged).
5. Optional: a companion smoke script `scripts/gs_smoke_retrieval.py` that wires `inject_workboard_top_k` into the GS driver and runs T=3, producing a log that shows "Relevant peer commits" blocks in worker prompts. Manual run, not required for CI.

## File structure

**New**:
- `worker/retrieval.py` — `Encoder`, `Retriever` protocols; `SentenceTransformerEncoder`, `FakeEncoder`, `CosineRetriever`.
- `tests/test_retrieval.py` — 3 retriever correctness tests + 1 encoder cache test (via mock).
- `tests/test_retrieval_hooks.py` — 4 hook factory tests.
- Optional: `scripts/gs_smoke_retrieval.py` — manual smoke.

**Modify**:
- `worker/hooks.py` — add `inject_workboard_top_k` + `inject_scratch_top_k` factories. Existing hooks untouched.

**No change** (by design):
- `orchestrator/*`, `scenarios/*`, `memory/*`, `env/*`, `worker/worker.py`, `worker/react.py`, `tests/test_hooks.py`.

## Open Questions (resolved here)

- **BAAI/bge-m3 default or lighter default?** → bge-m3, for consistency with the legacy `Memento-S/core/router.py` and because the checkpoint is likely already cached locally.
- **Cache scope?** → per-encoder-instance, content-hash keyed, in-memory. Disk persistence left to future work; for now users who want warm cache across runs can keep the `SentenceTransformerEncoder` instance alive across runs (e.g., make it a module-level singleton in a scenario).
- **Corpus granularity?** → H2 section. The section name becomes part of the embedded text (so "agent_0: action=5" is retrievable as a whole unit including the speaker).
- **Multiple `PreStepHook`s composing cleanly?** → milestone 3 already delivered this; each hook runs in list order, each sees the previous one's modified messages. Retrieval hooks + the existing `inject_workboard_on_start` can be composed (retrieval replaces the full-workboard inject in practice, but nothing enforces exclusivity).
