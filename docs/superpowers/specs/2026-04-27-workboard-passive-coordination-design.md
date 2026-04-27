# Workboard Passive Coordination — Design

**Date:** 2026-04-27
**Branch:** `game`
**Depends on:** milestones 1–5 (bilevel architecture, worker stack, hooks, retrieval, Overcooked integration)
**Status:** Design pending user review.

## Goal

Re-cast the shared workboard from an **agent-authored coordination medium** to a **driver-authored, condition-gated progress log**. Reads become passive (always injected), writes become declarative (driver evaluates a J-ascent condition; agents never decide *whether* to write). Replan no longer rewrites the workboard — strategy reads it as additional evidence.

This is the concrete implementation of the gated-ascent write rule from the Bilevel Coordinated Reflection algorithm, with two intentional simplifications (see "Deviations from algorithm" below).

## Non-Goals

- LLM-authored reflection candidates ($c_i$ in the algorithm). The current implementation auto-derives the log line from `(macro, j_before, j_after)`.
- Memory-conditional $J(m_e)$ via counterfactual rollout. The current implementation uses a state-based proxy (`-min_steps_to_delivery(state)` for Overcooked; analytic utility for Gaussian Squeeze).
- Beating any RL baseline. This is an architectural rework, not a benchmark change.

## Background

### Today's workboard semantics

In `scenarios/overcooked/driver.py`:

1. On every replan, `workboard.clear()` then `workboard.append("agent_i", subtask_brief)` — orchestrator uses the workboard as a dispatch channel for per-agent intent.
2. Workers are equipped with `read_workboard` + `edit_workboard` (from `worker/tools/workboard.py`); LLM decides when to call `edit_workboard`.
3. A per-turn gated-ascent rollback wraps each worker turn (`driver.py:183-227`): snapshot before, compare J after; if worker wrote but J didn't shrink the gap, `workboard.overwrite(snapshot)` discards the writes.
4. Read injection: `inject_workboard_on_start` (only step 0 of each worker turn).
5. State injection: none — workers must call `observe(agent_id)` / `get_status()` to see the kitchen.

### Problems

- Three writers (orchestrator overwrite + worker LLM + driver rollback) tangle together; the workboard's contract is unclear.
- Rollback runs *after* the LLM committed text, wasting a write/read cycle on text that may be discarded.
- Workers can hallucinate or write self-serving content; the gate filters but doesn't prevent the cost.
- Strategy never sees the workboard during replan — turn-level evidence is invisible to the orchestrator.
- State must be polled via tool calls, so behavior depends on whether the LLM remembers to `observe`.

## Design

### 1. Workboard as progress log

The workboard contains exactly one section: `## progress`. Lines are appended in time order, one per accepted gated write:

```
## progress
- step 7 agent_0: pickup ingredient_0 → opt 12→10
- step 9 agent_1: place_in pot_0 → opt 10→9
- step 11 agent_0: deliver → opt 9→6
```

`opt` = `min_steps_to_delivery()` (oracle, exact). The line is a verifiable claim that this macro caused J to ascend.

Lifecycle:

- `workboard.clear()` runs **once at episode start** (driver, before main loop).
- Replan never touches the workboard.
- Worker turns never directly write the workboard.

### 2. Gated-ascent auto-write (driver)

After each worker turn, the driver runs:

```
j_before  ← env.min_steps_to_delivery()  # taken before worker.run()
state     ← env.get_state()              # taken after worker.run()
j_after   ← env.min_steps_to_delivery()
macro_cmd ← extract_last_do_plan(result.steps)

if (j_before is not None and j_before > 0
    and j_after is not None and j_after > 0
    and j_after < j_before
    and macro_cmd):
    workboard.append(
        "progress",
        f"- step {state.step} agent_{i}: {macro_cmd} → opt {j_before}→{j_after}"
    )
```

Mock adapters (no `min_steps_to_delivery`) and turns where J cannot be computed silently skip the write. Turns where the worker emitted no `do_plan` macro skip the write (no causal attribution possible).

The existing `wb_snapshot` / `workboard.overwrite(snapshot)` rollback block is **deleted** — there is no LLM write to roll back.

### 3. Tool-layer changes

**`worker/tools/workboard.py`** — generic layer, applies to all scenarios:

- Remove `edit_workboard`. Only `read_workboard` remains.
- Workers can no longer write the workboard via the generic tool layer.

**`scenarios/overcooked/tools.py`**:

- Remove `observe(agent_id)` and `get_status()`. State is injected automatically (see §4).
- Worker tool surface in execution phase becomes: `do_plan`, `read_workboard`, `read_scratch`, `write_scratch`.

**`scenarios/gaussian_squeeze/tools.py`**:

- `commit_action(int)` is preserved. It is a structured action commitment (single int, 1:1 with env action), not free-form coordination text — different category from `edit_workboard`.

### 4. Hook composition (passive read of state + workboard)

In `worker/hooks.py`, add:

```python
def inject_state_every_step(state_provider: Callable[[], str]) -> PreStepHook:
    """Pre-hook: every step, append the current per-agent state view to system message."""
```

`state_provider` is a closure (e.g. `lambda: render_agent_view(adapter.get_state(), agent_id)`) so the hook stays scenario-agnostic.

In `scenarios/overcooked/driver.py`, every `ReactAgent` gets:

```python
ReactAgent(
    llm=worker_llm, max_steps=5,
    pre_step_hooks=[
        inject_workboard_every_step(workboard),         # was: inject_workboard_on_start
        inject_state_every_step(lambda: render_agent_view(adapter.get_state(), agent_id)),
    ],
)
```

In `scenarios/gaussian_squeeze/driver.py`, switch `inject_workboard_on_start` → `inject_workboard_every_step`. State injection is unnecessary (each worker's brief already contains its $\tau_i$).

### 5. Strategy reads workboard at replan

`scenarios/overcooked/strategy.py`:

- `OvercookedStrategy.__init__` accepts an additional `workboard: MemoryPort` parameter.
- `_STRATEGY_PROMPT` gains a new block between `state_text` and `history_block`:
  ```
  === RECENT EFFECTIVE ACTIONS (workboard progress log) ===
  {workboard_text}
  ```
- `decompose_with_state` reads `workboard.read()` (or its progress section) and formats it into the prompt. If the section exceeds a threshold (e.g. 30 lines), trim to last 30.
- `scripts/oc_smoke.py` updated to pass `workboard` when constructing the strategy.

### 6. Cheap-talk planning rounds

The `config.n_planning_rounds > 1` code path in `driver.py:120-151` is preserved (may be re-purposed in future milestones). With `edit_workboard` removed, workers entering those rounds can only `read_workboard` — they observe peers' (driver-authored) progress but cannot negotiate via writes. `role.py` prompt strings about "edit the workboard before/after your turn" are deleted.

### 7. Subtask brief no longer enters workboard

`driver.py:91-94` (`workboard.clear()` + per-agent `append`) is removed. Subtask briefs travel solely through `worker.run(sub.description)`. The `Subtask.description` content stays unchanged.

## Data flow (after changes)

```
Episode start: workboard.clear()

loop:
    state ← env.observe_global()

    if replan event:
        workboard_text ← workboard.read()
        subtasks ← strategy.decompose_with_state(state_text, replan_reason, workboard_text, orch_log)
        # No workboard write here.

    for agent_i in agents:
        j_before ← env.min_steps_to_delivery()
        # Pre-step hooks inject (each step) into worker_i's system message:
        #   - workboard.read()  (full progress log)
        #   - render_agent_view(state, i)  (per-agent state view)
        result ← worker_i.run(subtasks[i].description)
        macro_cmd ← extract_last_do_plan(result)
        state ← env.get_state()
        j_after ← env.min_steps_to_delivery()
        if j_after < j_before and macro_cmd is not None:
            workboard.append("progress", f"- step {state.step} agent_{i}: {macro_cmd} → opt {j_before}→{j_after}")

    if delivery completed and J-ascent vs replan-baseline:
        orch_log.append("OC reflection ... [gated-write OK]", ...)   # unchanged
```

## Memory roles after changes

| Layer | Writer | Trigger | Readers | Purpose |
|---|---|---|---|---|
| `orch_log` (m_o) | driver | each replan + each gated delivery reflection | strategy | Cross-episode strategy evolution (slow timescale) |
| `workboard.progress` (m_e) | **driver only** | **`j_after < j_before` after a worker turn** | strategy (replan), all workers (every-step injection) | Within-episode causal log of effective macros (fast timescale) |
| `scratches[i]` | worker_i | LLM-decided | worker_i | Per-agent self-model (private) |

Invariants:

1. Workers cannot write the workboard. (`edit_workboard` does not exist; only `read_workboard`.)
2. Workers cannot write peers' scratches. (`write_scratch` is bound to agent_i.)
3. Every `## progress` line corresponds to a verified J-ascent. No intent, no reflection, no LLM-authored text.
4. Replan never erases the workboard — it only reads it.
5. Workers do not decide when to look at state or workboard — hooks inject every step.

## Mapping to the Bilevel Coordinated Reflection algorithm

| Algorithm symbol / step | This implementation |
|---|---|
| $m_o$ (strategy memory) | `orch_log` (`MarkdownMemory`, persistent across episodes) |
| $m_e$ (shared workboard) | `workboard.progress` (cleared per episode) |
| $\tau^k$ (decomposition) | `OvercookedStrategy.decompose_with_state(...)` |
| Slow timescale $\beta_k$ | episode boundary; orch_log update via gated reflection on delivery |
| Fast timescale $\alpha_t$ | per-agent turn within an episode |
| Phase II read full $m_e$ | `inject_workboard_every_step` (every-step pre-hook injection) |
| Phase II generate action $x_i$ | `do_plan(macro)` macro selection |
| Phase II commit/discard on $J$-ascent | `workboard.append(...)` iff `j_after < j_before` |
| Phase III meta-reflection $r_o$ → $m_o$ | existing `[gated-write OK]` block in `driver.py:235-264` |

### Deviations from algorithm

**Deviation 1 — Reflection candidate $c_i$ omitted.** The algorithm samples both $x_i$ (action) and $c_i$ (reflection text) from the LLM, with the gate applied to $c_i$. This implementation removes $c_i$ entirely; the driver auto-derives the log line from `(macro, j_before, j_after)`. Trade-off: simpler, zero hallucination risk, but loses LLM expressive power for explaining *why* a macro worked. Acceptable because the rendered macro + J delta is sufficient for downstream coordination signals at this scale (small Overcooked grids, ≤4 agents).

**Deviation 2 — $J(m_e)$ replaced by state-based proxy.** The algorithm defines $J(m_e) := \mathbb{E}_{x \sim p_{LLM}(\cdot \mid \tau, m_e)}[U(x)]$ — a memory-conditional functional. This implementation uses $J(\text{state}) = -\text{min\_steps\_to\_delivery}(\text{state})$ for Overcooked (oracle simulation; the planner already knows distance-to-optimal). For Gaussian Squeeze, $J = U(\text{action})$ analytically. Trade-off: loses the formal "memory's marginal contribution to expected utility" semantics, but is a reasonable proxy because (a) workboard content's effect on future utility is mediated by future agents' decisions which manifest in state, and (b) computing the true memory-conditional $J$ would require counterfactual rollout (expensive).

**Deviation 3 — Synchronous rather than asynchronous scheduling.** The algorithm permits asynchronous active-worker sets $I^t$ with their own $\sigma_i(t)$ read offsets. This implementation iterates agents round-robin within a turn ($I^t = \{i\}$, single-agent). Algorithmically a special case; not a semantic regression.

These deviations are documented so future work can lift them without re-deriving the design.

## Affected files

| File | Change |
|---|---|
| `worker/tools/workboard.py` | Remove `edit_workboard`. Keep `read_workboard`. |
| `worker/hooks.py` | Add `inject_state_every_step(state_provider)`. |
| `scenarios/overcooked/driver.py` | Move `workboard.clear()` to episode-start scope. Remove replan-time `clear()` + per-agent `append`. Remove `wb_snapshot` / `workboard.overwrite(snapshot)` block. Add J-ascent auto-append after each worker turn. Switch hook composition to `pre_step_hooks=[inject_workboard_every_step, inject_state_every_step]`. |
| `scenarios/overcooked/strategy.py` | `__init__` accepts `workboard: MemoryPort`. Prompt gains `=== RECENT EFFECTIVE ACTIONS ===` block. |
| `scenarios/overcooked/tools.py` | Remove `observe` and `get_status` from the toolset returned by `make_overcooked_tools`. |
| `scenarios/overcooked/role.py` | Delete prompt lines about `edit_workboard` cadence; replace with "read the workboard to see which teammate macros recently advanced the dish". |
| `scenarios/gaussian_squeeze/driver.py` | Switch `inject_workboard_on_start` → `inject_workboard_every_step`. |
| `scripts/oc_smoke.py` | Pass `workboard` into `OvercookedStrategy(...)`. |

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Long episodes inflate the progress log → larger every-step injection budget. | Trim to last N lines (default N=30) inside `inject_workboard_every_step` *for Overcooked context only* (parameterise the hook). |
| Removing `observe` / `get_status` blocks workers from re-checking state mid-turn. | State is now auto-injected every step, so re-checking is unnecessary. If a future scenario needs explicit re-poll, add a per-scenario tool. |
| Strategy seeing the workboard could cause it to over-fit to recent effective macros. | Already mitigated: orch_log's `[gated-write OK]` history (cross-episode) and current `state_text` keep the prompt grounded. The workboard block is supplementary, not primary. |
| `n_planning_rounds > 1` becomes a no-op for coordination since workers cannot write. | Code path retained for future use; documented in §6. |

## Acceptance criteria

1. `oc_smoke.py` runs to completion without errors; the resulting `workspace/.workboard.md` contains only `## progress` entries; no `## agent_i` intent sections.
2. Every line in `## progress` matches the regex `^- step \d+ agent_\d+: .+ → opt \d+→\d+$` and the second `opt` value is strictly less than the first.
3. `gs_smoke.py` runs to completion; workers commit actions via `commit_action`; per-step workboard injection is observed in the trace.
4. No worker tool call to `edit_workboard` exists in any post-change run (the tool is gone from the schema).
5. `OvercookedStrategy` prompt at replan time contains the `RECENT EFFECTIVE ACTIONS` section sourced from `workboard.read()`.

## Open questions (for user review)

- Should the trim cap (N=30) be a config knob or a hard-coded constant for now?
- Should the J-ascent log line additionally include `score` or stay as `step / agent / macro / opt-delta` only?

## Out of scope

- Re-introducing $c_i$ (LLM-authored reflection) — left for a future milestone.
- Memory-conditional $J(m_e)$ via counterfactual rollout.
- Asynchronous worker scheduling.
- Cross-scenario abstraction of the gated-ascent write (currently hand-coded in each driver; a shared helper can come later).
