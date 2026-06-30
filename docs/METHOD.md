# Method — Bilevel LLM Coordination

How the current `bilevel_llm` stack actually runs, derived from the code in
`orchestrator/`, `scenarios/{resource_contest,overcooked}/`, and `worker/`.

This is the **operational** description: what code path runs each tick. The
formal model (Stackelberg-style two-timescale game over external memories)
is in the paper draft.

---

## 1. The picture in one paragraph

A frozen LLM **orchestrator** writes natural-language plans to a shared markdown
**workboard** (`m_e`). Frozen LLM **workers**, one per agent, read the
workboard, take tool-mediated actions in the env, and write back. After each
worker batch, the orchestrator inspects what happened and either keeps the
plan or replans. A persistent **`orch_log`** (`m_o`) accumulates summaries of
prior planning windows; the orchestrator conditions its next plan on it. No
gradient updates anywhere — all adaptation is text edits to `(m_e, m_o)` plus
per-worker `scratch`.

Three memory regimes, three timescales:

| Memory             | File                                 | Lifetime              | Who writes            |
|--------------------|--------------------------------------|-----------------------|-----------------------|
| `workboard` (m_e)  | `.workboard.md`                      | Cleared per planning window | Workers (gated)   |
| `orch_log` (m_o)   | `.orchestrator-log.md`               | Persistent across episodes  | Orchestrator + driver (gated reflections) |
| `scratch_i`        | `.agent-<i>.md`                      | Persistent across rounds    | Worker i             |

---

## 2. Components

### 2.1 Orchestrator (`orchestrator/orchestrator.py`)

A thin coordinator. Given a task, it:

1. Calls a scenario-specific `DecomposeStrategy.decompose(...)` to produce
   `Subtask`s (one per agent, each carrying a natural-language brief and a
   `role_name`).
2. Spawns one `Worker` per subtask through a `worker_factory`, running them
   concurrently with `asyncio.Semaphore(max_parallel)`.
3. Optionally runs `K` rounds against the same decomposition with the
   workboard persisting between rounds (`run_rounds`).

The orchestrator itself is **scenario-agnostic** — all the smarts live in the
strategy class.

### 2.2 Worker (`worker/worker.py` + `worker/react.py`)

Each worker wraps a `ReactAgent` (think → tool-call → observe loop, capped at
`max_steps`). The agent gets:

- A scenario-specific `Role` system prompt (e.g. `RC_PLAYER`, `COOK_WORKER`).
- A tool list (`commit_action`, `do_plan`, `observe`, `read_workboard`,
  `edit_workboard`, `read_scratch`, `write_scratch`, …).
- A `pre_step_hook = inject_workboard_on_start(workboard)` that prepends the
  workboard's current contents to the model's context at the start of each step.

The worker is given the subtask description as its prompt and runs until it
emits a `final` answer or hits `max_steps`.

### 2.3 Memory backends (`memory/markdown.py`)

`MarkdownMemory` — append-only or overwriteable markdown file with file-lock-
protected reads/writes. `persistent=True` blocks accidental `overwrite("")`
calls; callers must explicitly opt in via `reset_*` flags.

---

## 3. Resource Contest flow (`scenarios/resource_contest/driver.py`)

Stationary or non-stationary cap-allocation game. `T` rounds, `N` agents, shared
budget `C = Σ τ_i`. Reward `R_t = Σ τ_i · effective_x_i`.

### Per-episode setup
1. Create three memories under `workspace/`: `.workboard.md`, `.orchestrator-log.md`
   (persistent), and one `.agent-<i>.md` scratch per agent (persistent). Reset
   them if `reset_memory=True`.
2. Instantiate `RCStrategy(llm, params, log_memory=orch_log, last_k=10)`.
3. Build an `Orchestrator` wired to `worker_factory` (closure that captures
   the current-round caps and produces tool-armed workers).

### Per-round loop (t = 0 … T−1)

```
for t in range(T):
    # 1. Refresh caps for the round (drift configs use t-dependent caps)
    current_caps = params.caps_at(t)

    # 2. Strategy LLM call → upper-level allocation τ
    #    RCStrategy reads last_k entries of orch_log, computes
    #    best_observed_x per agent, asks LLM for τ over the simplex.
    #    Falls back to uniform τ if LLM/JSON parse fails.
    subtasks = RCStrategy.decompose(...)   # produces N briefs, each with τ_i

    # 3. Workers run in parallel (asyncio.Semaphore = N)
    #    Each Worker:
    #      a. reads scratch — has M_i been recorded?
    #         YES  → commit_action(M_i)            (1 tool call)
    #         NO   → commit_action(10) → env clips → write_scratch("M=<x>")
    #      b. final answer = the integer effective_x reported by env
    pairs = orch.run_pairs(f"round {t}")

    # 4. Authoritative effective_x is read from AgentEnvState
    #    (NOT parsed from the worker's free-text answer — workers hallucinate).
    x_eff = [st.last_effective for st in current_env_states]

    # 5. Compute reward + regret; append a structured line to orch_log:
    #      "RC t=<t> | reward=<r> tau=<...> x=<...> x_input=<...>"
    #    RCStrategy._RECORD_RE parses these on the next round.
```

### The strategy's prompt (`RCStrategy._DECOMPOSE_PROMPT`)

Tells the LLM:
- Linear payoff over the simplex → concentrate all budget on the largest-cap
  agent.
- Suggested policy: t=0 explore uniformly; t≥1 argmax + small exploration slice;
  ≥3 consistent argmaxes → concentrate fully.

Returns `{"tau": [...], "reasoning": "..."}`. `tau` is projected to the simplex
(clip ≥ 0, renormalise to sum = budget). Fallback when parsing fails: uniform.

### Why workers exist at all here
Each worker's job is to **discover its own hidden cap M_i** and commit it. The
scratch memory is the trick — after round 1 every agent's scratch contains
`M=<value>`, so subsequent rounds are 1-tool-call. Workboard is informational
(workers can read other commits but don't strictly need to).

---

## 4. Overcooked V2 flow (`scenarios/overcooked/driver.py`)

Cooperative cooking, `max_steps=200`, n_agents=2, 3-onion recipe, +20/delivery.

This is the richer driver — it has **event-driven replanning** and
**gated-ascent reflection**.

### Per-episode setup
1. Resolve adapter in preference order: `OriginalAdapter` (overcooked_ai,
   has GreedyHumanModel + frame rendering) → `OvercookedAdapter` (JaxMARL)
   → `MockAdapter`.
2. **Auto-load GT V-table** if `experiments/oc/ground_truth/<layout>.pkl`
   exists (currently `cramped_room` only). This switches `_steps_to_delivery`
   from a noisy stochastic rollout to an O(1) exact lookup.
3. Build memories (workboard, orch_log, scratches) and an
   `OvercookedStrategy(llm, n_agents, log_memory=orch_log)`.

### Outer planning loop

```
while not state.done:
    # === PLAN ===
    state_text = render_global(state)
    subtasks = strategy.decompose_with_state(
        state_text=state_text,
        replan_reason=replan_reason,         # "episode start" / "delivery" / "agent N stuck" / "macro rounds exhausted"
        ctx=...,
    )
    # strategy returns N subtasks with role ∈ {gatherer, deliverer, flexible} + detail string
    #
    # The prompt explicitly prefers "[gated-write OK]" reflections in orch_log
    # over other history (see §4.3).

    workboard.clear()                        # wipe per-window
    for sub in subtasks:
        workboard.append(f"agent_{sub.index}", sub.description)
    orch_log.append("OC step=... replan=<reason>", state_text + assignments)

    # Snapshot V(s_start_of_window) for gated-ascent reflection
    optimal_at_replan = _steps_to_delivery(adapter)
    step_at_replan = state.step

    # === OPTIONAL: cheap-talk planning rounds ===
    # If config.n_planning_rounds > 1, workers run K-1 "no-execute" rounds with
    # only observe + workboard tools (no do_plan). They read each other's
    # intentions, update their own workboard section, then bail with final='planned'.
    # This is pure coordination overhead; produces no env effect.
    for k in range(config.n_planning_rounds - 1):
        for agent_id in range(n_agents):
            run_worker_with_tools(plan_tools_only)

    # === EXECUTE ===
    while not state.done and not replan_reason and macro_rounds < 50:
        for agent_id in range(n_agents):
            wb_snapshot = workboard.read()
            j_before    = _steps_to_delivery(adapter)   # V(s)

            worker.run(subtask)                          # 1 ReAct loop, max_steps=5
            state = adapter.get_state()
            j_after = _steps_to_delivery(adapter)

            # PER-TURN WORKBOARD GATE (see §4.2)
            if workboard changed and not (j_after < j_before):
                workboard.overwrite(wb_snapshot)         # roll back markdown writes
                # (env action is irrevocable; only notes get rolled back)

        # Event check after the worker batch:
        if state.score increased:
            n_deliveries += 1
            # ORCH_LOG REFLECTION GATE (see §4.3)
            replan_reason = f"delivery completed ({n_deliveries})"
        for aid in stuck_agents:
            if not deliberate_wait:
                replan_reason = f"agent {aid} stuck"; break

    if not replan_reason: replan_reason = "macro rounds exhausted"

return {score, steps, deliveries, replans}
```

### 4.1 Tools workers see

`observe`, `get_status`, `do_plan(cmd)`, `read_workboard`, `edit_workboard`,
`read_scratch`, `write_scratch`. The macro commands available to `do_plan` are
`pickup ingredient_0 / plate_pile`, `place_in pot_0`, `deliver`, `wait_near
pot_0` — each invokes the kitchen `planner` to expand into primitive moves.

The `COOK_WORKER` role prompt enforces a **workboard protocol**: before the
first `do_plan` each turn, workers write their intent under a stable
`agent_<id>` heading (overwriting their own prior notes); after the turn, they
overwrite again with what actually happened. This is the cooperation signal
their teammate reads.

### 4.2 Per-turn workboard gate (J(m_e) ascent)

After each worker turn, the driver compares `V(s)` before and after:

- `J = −V(s)` — lower V means closer to a delivery.
- If the worker modified the workboard *and* V did not strictly decrease, the
  workboard text is rolled back to the pre-turn snapshot. The env action that
  the worker already executed is **not** undone — only the markdown notes.

This filters cooperation chatter that didn't actually move the team closer to
scoring.

Skipped when `V` is unavailable (mock adapter, deadlock state, no GT table).

### 4.3 Cross-window reflection gate (J(m_o) ascent)

At each delivery the driver computes `gap = actual_steps − optimal_at_replan`.
A reflection is appended to `orch_log` as
`OC reflection step=... delivery#N [gated-write OK]` **only if** `gap`
strictly improves over `best_delivery_gap` so far. Otherwise the reflection is
discarded entirely.

`OvercookedStrategy`'s prompt instructs the planning LLM to *prefer*
`[gated-write OK]` history entries when picking new assignments. So the slow-
timescale memory only retains *verified* plan templates.

### 4.4 Replan triggers

A planning window ends (and the outer loop fires again) on any of:

1. `state.score` jumped (delivery happened).
2. An agent's `_position_history` shows `stuck_threshold` identical positions
   AND the last macro wasn't a deliberate `wait_*`.
3. `macro_rounds == 50` without either of the above.
4. `state.done` (episode end).

### 4.5 Known caveat (LOG.md 2026-05-18)

The "oracle" label in `experiments/oc/run.py` refers to `GreedyHumanModel`,
which is **stochastic** (±20-step noise on the same fresh-reset state). The
real oracle is the BFS-built V-table; loading it switches
`_steps_to_delivery()` from rollout-fallback to deterministic lookup. Without
the GT table, every gated-write gate above degenerates into RNG.

---

## 5. Differences between RC and OC

| Aspect                         | Resource Contest                                | Overcooked V2                                                |
|--------------------------------|-------------------------------------------------|--------------------------------------------------------------|
| Replanning                     | Every round (fixed cadence, T rounds total)     | Event-driven: delivery / stuck / macro-cap                   |
| What the strategy decides      | τ vector over simplex (continuous allocation)   | Role per agent + free-text detail (gatherer/deliverer/flex)  |
| Worker ReAct budget            | `max_steps=8`                                   | `max_steps=5` per turn; `max_macro_rounds=50` per window      |
| Workboard gate                 | None (informational only)                       | Per-turn: rollback writes if `V(s)` didn't strictly decrease |
| Reflection gate (orch_log)     | Structured `reward / tau / x` lines, all kept   | `[gated-write OK]` reflections only on monotone gap-shrink   |
| J / utility proxy              | Σ-reward (read directly from env)               | `J = −V(s) = −min_steps_to_next_delivery`                    |
| Multi-round "cheap talk"       | n/a                                             | Optional `n_planning_rounds−1` no-execute coordination rounds|
| Determinism source             | Fixed `env_state.last_effective` (env truth)    | GT V-table (when loaded); else stochastic rollout            |

---

## 6. Pseudocode (universal form)

```
init:
    workboard ← empty
    orch_log  ← persistent (carried across episodes)
    scratch_i ← persistent per agent

per planning window:
    plan ← strategy_LLM(state, orch_log[recent], scratch_i[summarised])   # m_o → plan
    workboard ← write(plan)                                                # plan dropped into m_e

    for round in 1..K:                            # K may be 1 (RC) or many (OC, event-driven)
        for agent i in parallel:
            obs  ← worker_LLM_i(role_i, subtask_i, workboard, scratch_i)
            act  ← obs.tool_calls
            env.step(act); workboard maybe updated by worker
            # Gate (OC only): if workboard changed but J(m_e) didn't ascend, rollback
        if replan_event: break

    # Slow-timescale write-back, gated:
    if delivery and gap < best_gap_so_far:
        orch_log.append("[gated-write OK] " + plan_summary + " | actual=... optimal=...")
        best_gap_so_far ← gap
```

The two scenarios are concrete instantiations of this skeleton with different
`strategy_LLM`, different J proxies, and different gate conditions.

---

## 7. Files to grep when reading this

- Orchestrator coordination — `orchestrator/orchestrator.py`
- RC strategy + prompt — `scenarios/resource_contest/strategy.py:60–110`
- OC strategy + prompt — `scenarios/overcooked/strategy.py:18–55`
- RC driver (round loop) — `scenarios/resource_contest/driver.py:93–143`
- OC driver (event-driven loop) — `scenarios/overcooked/driver.py:109–308`
- Per-turn workboard gate — `scenarios/overcooked/driver.py:232–248`
- Cross-window reflection gate — `scenarios/overcooked/driver.py:260–281`
- V-table loader — `scenarios/overcooked/driver.py:333–337`
- Worker hook — `worker/hooks.py` (`inject_workboard_on_start`)
- RC role / suggested loop — `scenarios/resource_contest/role.py`
- OC role / workboard protocol — `scenarios/overcooked/role.py`
