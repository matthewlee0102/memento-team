# Multi-round Dispatch + Hook Composition — Design

**Date:** 2026-04-15
**Branch:** `game` (continues milestone 1 + 2 work)
**Depends on:** milestone 2 (branch state at commit `65bef4d` or later).
**Status:** Design pending user review.

## Goal

Two strictly-additive extensions to the bilevel architecture:

1. **Hook composition** — `ReactAgent` accepts a *list* of pre/post step hooks (executed in order), not just one. Enables users to compose memory / retrieval / writeback algorithms as independent hook modules.
2. **Multi-round dispatch** — `Orchestrator.run_rounds(task, n_rounds)` runs the same set of workers K times within a single timestep, with the workboard persisting across rounds. Enables scenarios that need in-timestep coordination (cheap talk, negotiation) without changing the single-round path.

Both are parametric — default behavior is unchanged. The old API (milestone 1 + 2 smoke, 60 tests) keeps working byte-for-byte.

## Non-Goals

- No new scenario (IPD, public goods, etc.). Infrastructure only; GS remains the only exercised scenario. Future scenarios can opt in via `run_rounds`.
- No round-aware re-planning by `GSStrategy`. Strategy LLM is still called **once per timestep**; the K rounds replay the same plan with accumulating workboard state. (A future strategy can override this.)
- No hook chaining primitives beyond list-execution (no "filter then transform" DSL).

## Terminology

| Term | Scope | API |
|---|---|---|
| **Episode** | One full run (T timesteps) | `run_episode(T=10, n_rounds=K)` |
| **Timestep** (t) | One "move" of the game; produces exactly one reward | `orch.run_rounds(task, K)` |
| **Round** (r, 0..K-1 within a timestep) | One synchronous fan-out to N workers; workers see workboard state from all prior rounds of the same timestep | `asyncio.gather(N workers)` inside `_arun_rounds` |

Workers' `Worker.run()` is called **K times per agent per timestep**. Strategy LLM is called **once per timestep**. Orch_log records **K entries per timestep** (one per round) for full trace.

## Part C — Hook Composition

### Interface

```python
ReactAgent(
    llm,
    max_steps=20,
    pre_step_hook: PreStepHook | None = None,         # back-compat singular
    post_step_hook: PostStepHook | None = None,       # back-compat singular
    pre_step_hooks: list[PreStepHook] | None = None,  # new plural
    post_step_hooks: list[PostStepHook] | None = None,
)
```

Rules:

- Singular and plural forms are **mutually exclusive** on the same side. Passing both `pre_step_hook=` and `pre_step_hooks=` raises `ValueError`. The two sides (pre vs post) are independent.
- Internally, both forms normalize to `self._pre_hooks: list[PreStepHook]` and `self._post_hooks: list[PostStepHook]`. Singular-form input becomes a 1-element list; `None` becomes `[]`.
- Per step, hooks are called in list order. `safe_call_*` wraps each individually — a failing hook does not block the next one or the LLM call.
- `messages` returned by pre-hook N is passed to pre-hook N+1 (pipeline semantics).

### Test additions

- `test_react_hooks.py` gains 3 tests:
  - list of two pre-hooks are both called, in order, and their mutations compose.
  - list of two post-hooks both receive the same `StepInfo`.
  - passing both singular and plural raises `ValueError`.

### Backward compatibility

All 60 existing tests — including the milestone-2 tests that use `pre_step_hook=inject_workboard_on_start(...)` — must keep passing. The singular form is normalized to `[singular]` at init time.

## Part B — Multi-round Dispatch

### New Orchestrator API

```python
class Orchestrator:
    def run(self, task: str) -> str:                               # existing
    def run_pairs(self, task: str) -> list[tuple[int, str]]:        # existing (milestone 2)
    def run_rounds(self, task: str, n_rounds: int = 1)              # new
        -> list[list[tuple[int, str]]]:
```

`run_rounds` returns a list of K elements; each element is the round's `list[(subtask_index, final_answer)]` as produced by `run_pairs` today.

Relationship:
- `run_pairs(task)` = `run_rounds(task, 1)[0]` (internal code path merges)
- `run(task)` = string-joined version of `run_pairs` (unchanged)
- Default `n_rounds=1` means **no behavior change** for any existing caller.

### Workboard lifecycle

| Boundary | Behavior |
|---|---|
| Start of `run_rounds(task, K)` | `workboard.clear()` (as today) |
| Between rounds within the same timestep | **Do not clear**; workers see accumulated commits |
| Between timesteps (driver loops `run_rounds` T times) | Each call clears at start (as today) |

### Subtask description per-round

When `n_rounds > 1`, each round prepends a marker to every subtask's description:

```
[Round r+1/K]
<original description from decompose>
```

When `n_rounds == 1`, no prefix is added (byte-identical to today). This keeps all existing tests + GS strategy descriptions unchanged.

### orch_log format

Per round, one entry appended:

Header: `Task <iso-ts> — "<task summary>" [round r+1/K]` (only when K > 1; no "[round ...]" suffix when K=1 to preserve current format).

Body: same shape as today (Decomposition / Final output / Score).

GS driver separately writes its own `GS t=<t> round=<r>` entries with x / reward / tau / actions per round. The final-round entry is authoritative for reward calculation.

### LLM call budget

For a T-timestep episode with K rounds per timestep:

- Strategy LLM: **T** calls (once per timestep at round 0; rounds 1..K-1 reuse the same plan).
- Worker LLMs: **T × K × N × (ReAct avg steps)** calls.

This keeps strategy cost linear in T even as K grows. A future `RoundAwareStrategy` could override `Orchestrator._arun_rounds` if per-round replanning is ever needed.

### GS driver integration

```python
run_episode(params, T, n_rounds=1, workspace=..., trace_path=...)  # NEW n_rounds param
```

- Default `n_rounds=1` preserves current smoke behavior 1-to-1.
- `gs_smoke.py` top-of-file `N_ROUNDS = 1` constant (editable).
- Per-round commits are extracted from `run_rounds(...)[-1]` (the last round's pairs) for reward calculation; earlier rounds' pairs are logged to orch_log for trace.

## Memory-tier invariants reconfirmed (unchanged)

| Tier | Across rounds within timestep | Across timesteps |
|---|---|---|
| `orch_log` | Appended per round | Persistent |
| `workboard` | **Persists** (new; was moot) | Cleared at start of each timestep |
| `agent_scratch[i]` | Persistent (agent can update it each round) | Persistent |

## Tests

- `test_react_hooks.py` — 3 new composition tests (part C).
- `test_orchestrator_rounds.py` (new file) — 4 tests for part B:
  - `n_rounds=1` returns same result shape as `run_pairs` (wrapped in outer list of length 1).
  - `n_rounds=2` dispatches workers twice; workboard from round 0 is visible in round 1.
  - `n_rounds=3` produces 3 entries in orch_log.
  - Round-marker `[Round r+1/K]` appears in subtask description only when `K > 1`.
- `test_gs_driver.py` — 1 new test: `run_episode_with_llms(..., n_rounds=2)` runs 2 rounds per timestep with FakeLLM scripts, asserts the **final** round's actions are used for reward.

## Files

**New**:
- `tests/test_orchestrator_rounds.py`

**Modify** (small, backward-compatible):
- `worker/react.py` — hook list normalization + per-step list invocation.
- `tests/test_react_hooks.py` — 3 new composition tests.
- `orchestrator/orchestrator.py` — add `run_rounds`; refactor `_arun_pairs` → `_arun_rounds` with `n_rounds` default 1; keep `run_pairs` as thin wrapper.
- `scenarios/gaussian_squeeze/driver.py` — `run_episode(..., n_rounds=1)`; inner loop consumes `run_rounds` and writes per-round orch_log entries.
- `scripts/gs_smoke.py` — expose `N_ROUNDS` constant near the top.
- `tests/test_gs_driver.py` — add the n_rounds=2 test.

**No change**: milestone 1 smoke (`scripts/smoke_test.py`), hooks module, Worker class, memory module, env module.

## Acceptance

1. All 60 existing tests pass with zero changes.
2. 7 new tests pass (3 hook-composition + 4 rounds + 1 GS-driver rounds).
3. `run_episode(..., n_rounds=1)` byte-matches current GS smoke output (on FakeLLM; real LLM varies).
4. `run_episode(..., n_rounds=2)` on GS produces orch_log with 2 entries per timestep.
5. Backward-compat: `Orchestrator.run`, `run_pairs`, existing Worker API, all public milestone-1/2 surfaces behave identically when no new parameter is set.

## Open Questions (resolved here)

- **Strategy LLM per round or per timestep?** — per timestep. Rationale: bounds cost at O(T) regardless of K; current decompose semantic suffices. A future scenario needing round-aware replanning can subclass.
- **Workboard clear policy?** — clear at start of each timestep (same as today). Do NOT clear between rounds (new; enables agents to see peer prior-round commits).
- **Round info in Subtask dataclass?** — No. Only as `[Round r+1/K]` prefix in `description` string. Keeps Subtask shape stable, avoids ripple through milestone-2 tests.
- **orch_log entries per round vs per timestep?** — per round. Full trace for viz; log file size grows linearly in K, acceptable.
