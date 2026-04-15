# Bilevel Coordination via Gaussian Squeeze — Design

**Date:** 2026-04-15
**Branch:** `game` (continues the milestone-1 work)
**Depends on:** `docs/superpowers/specs/2026-04-14-bilevel-simplification-design.md` (milestone 1 — must be merged/landed first)
**Status:** Design pending user review.

## Goal

Use the Gaussian Squeeze Game (GS) as the first non-trivial coordination scenario for the bilevel architecture. Demonstrate that:

1. The **upper level** (Orchestrator LLM) can do *strategic allocation* — estimate the hidden target μ from past rewards, then split a target sum x* across N agents as a per-agent allocation vector τ.
2. The **lower level** (Worker LLMs) can do *tactical execution* — given my allocation τ_i, my self-model in scratch, and (optionally) what peers have committed, pick an action a_i ∈ {0..9}.
3. Across timesteps, the system **learns** — orchestrator's estimate of μ tightens and per-agent bias is corrected, so Σa_i converges toward μ.

This is the first scenario where all three memory tiers (`orch_log` / `workboard` / `agent_scratch`) carry distinct, load-bearing roles, and where the `DecomposeStrategy` plug-in (reserved in milestone 1) is exercised for real.

## Non-Goals

- Beating RL baselines (IL/FMQ/MAAC). This is an architecture demo, not a benchmark.
- Heterogeneous agents with distinct roles. All N agents share the same `gs_player` Role.
- Continuous-action variants. We stay with `a_j ∈ {0,1,...,9}`.
- Writing real-time coordination algorithms (compressed inject, diff inject, etc.). The hook *interface* is delivered; the GS scenario uses one simple hook.

## The game

- N agents, each picks `a_j ∈ {0,1,...,9}`.
- Joint sum `x = Σ a_j`.
- Reward `G(x) = x · exp(-(x-μ)²/σ²)` — single-peaked at x ≈ μ.
- μ and σ are *hidden* from agents and orchestrator. They are inferred from observed `(x, reward)` pairs.
- Iterated for T timesteps.
- **Utility we optimize for:** minimize `|x − μ|` (the squeeze function is monotone in this for fixed σ — equivalent for ranking purposes).

Default smoke parameters: `N=5, μ=25, σ=5, T=20`.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│ Orchestrator (per timestep t)                                     │
│   1. GSStrategy.decompose(task, ctx):                             │
│        - Read orch_log: last K timesteps' (x, reward, τ, a, bias) │
│        - LLM call: estimate μ_hat, propose τ_vec                  │
│        - Returns N Subtask(i, "you are agent i, τ=τ_i, ...")      │
│   2. asyncio.gather over N workers (parallel), shared workboard    │
│   3. Aggregate final_answers as a_vec                              │
│   4. Compute x = Σa_i, reward = G(x), bias_i = a_i - τ_i           │
│   5. Append to orch_log (also feeds back into next timestep)       │
└──────────────────────────────────────────────────────────────────┘
                              │
                              │ N parallel
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ Worker_i (one per agent, per timestep)                            │
│   - role: GS_PLAYER (system prompt explains game + role + τ_i)    │
│   - tools: read_scratch, write_scratch, commit_action             │
│   - workboard tools auto-injected (always present)                 │
│   - agent_memory: agent_scratch[i] (persistent across timesteps)  │
│   - pre_step_hook: inject_workboard_on_start(workboard)            │
│   - ReactAgent loop ~3-5 steps:                                    │
│       read_scratch → (maybe read_workboard) → commit_action       │
│   - final_answer = a_i                                             │
└──────────────────────────────────────────────────────────────────┘
```

## Memory: three tiers, distinct roles

| Tier | Reader/Writer | Lifetime | Contents |
|---|---|---|---|
| `orch_log` | Orchestrator LLM (read), orchestrator code (write) | persistent across episodes | per-timestep records `{t, μ_hat, τ, a, x, reward, bias_i}` plus orchestrator's reasoning notes |
| `workboard` | All N workers of one timestep + orchestrator | cleared at start of each timestep (existing behavior) | one section per agent: `## agent_i` body = the action that agent committed |
| `agent_scratch[i]` | Worker i only (read+write via tools) | persistent across timesteps for that agent | self-model: "I tend to round τ down by 1" / "I should ignore peers if they're inconsistent" / running notes |

`orch_log` answers "what should the system do next?" (strategic memory).
`workboard` answers "what has happened *this* timestep?" (tactical, transient).
`agent_scratch[i]` answers "what kind of player am I?" (per-agent calibration).

## Decomposition strategy (the upper-level LLM call)

`scenarios/gaussian_squeeze/strategy.py`:

```python
class GSStrategy:
    """DecomposeStrategy implementation for Gaussian Squeeze."""

    def __init__(self, llm: LLM, n_agents: int, log_memory: MemoryPort, last_k: int = 10):
        self.llm = llm
        self.n = n_agents
        self.log = log_memory
        self.last_k = last_k

    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]:
        history = _parse_orch_log(self.log.read(), tail=self.last_k)
        prompt = _build_decompose_prompt(history, n=self.n)
        resp = self.llm.complete([{"role": "user", "content": prompt}])
        # Expect JSON: {"mu_hat": float, "tau": [float, ... N items], "reasoning": str}
        parsed = _parse_strategy_response(resp.content, n=self.n)
        return [
            Subtask(
                index=i,
                description=_build_worker_brief(
                    agent_id=i, tau_i=parsed["tau"][i],
                    mu_hat=parsed["mu_hat"],
                    bias_history=history.bias_for(i),
                ),
                role_name="gs_player",
            )
            for i in range(self.n)
        ]
```

The orchestrator LLM is asked to **think**, not to compute: it sees the recent `(x, reward)` table and per-agent bias means, and is asked to (a) estimate μ, (b) propose τ that compensates for known biases. Pure-numeric updates (running bias mean) are precomputed and shown to the LLM as features in the prompt — code does the bookkeeping, LLM does the inference.

## Worker brief (the lower-level prompt)

`Subtask.description` for agent `i` looks like:

```
You are agent i (out of N) in a Gaussian Squeeze coordination game.
Your allocation this timestep is τ_i = 5.4. The orchestrator's estimate of
the hidden target μ is 26.1.

Your historical bias (last K timesteps): mean(a_i - τ_i) = +0.7 — you
tend to overshoot your allocation. Consider compensating.

Tools you may use:
  - read_scratch / write_scratch — your private notes across timesteps
  - read_workboard — see what other agents have committed so far
  - commit_action(action: int) — final commit; this is your final answer

When ready, call commit_action with your chosen integer in {0..9}.
```

Workers are expected to terminate in 3-5 ReAct steps. `max_steps=8` for safety.

## Hook interface (new in milestone 2)

`ReactAgent` constructor extends with:

```python
pre_step_hook: Callable[[list[dict], StepInfo], list[dict]] | None = None
post_step_hook: Callable[[StepInfo], None] | None = None
```

Where `StepInfo` is a small dataclass:

```python
@dataclass
class StepInfo:
    step_idx: int
    raw_response: str | None         # the LLM's raw text this step (None on pre_step)
    parsed_action: dict | None        # parsed {"tool": ..., "args": ...} or None
    observation: str | None           # tool result text or None
    workboard: MemoryPort | None      # injected by Worker for hook convenience
    scratch: MemoryPort | None        # injected by Worker for hook convenience
```

Hook execution:
- `pre_step_hook(messages, step_info)` runs *before each* LLM call. Returns possibly-modified `messages`. `step_info.raw_response`/`parsed_action`/`observation` are `None` on entry.
- `post_step_hook(step_info)` runs *after each* LLM call + tool dispatch. Receives a fully-populated `step_info`. Returns nothing — side-effect only (write workboard, append log, write scratch).

Asymmetry is intentional: input-side mutation vs output-side observation. Post-hook needing to alter messages would be redundant with the next step's pre-hook.

The `BaseAgent` Protocol stays unchanged — hooks are a `ReactAgent`-specific extension. Future agents (LangGraph adapter, etc.) may opt in by exposing the same parameter names.

## Hooks delivered with milestone 2

`worker/hooks.py`:

1. **`inject_workboard_on_start(workboard)`** — pre_step hook. On step 0 only, appends a "Current workboard:" block to the system message. Other steps pass through unchanged. *Used by GS by default.*
2. **`inject_workboard_every_step(workboard)`** — pre_step hook. Every step, splices the latest workboard read into the system message. Reserved for future heavy-coordination scenarios.
3. **`record_step_to_scratch(scratch)`** — post_step hook. Appends a one-line summary of every step (action + observation snippet) to the worker's scratch. Useful for debugging; not used by GS by default.

These three concrete hooks plus the protocol prove the interface is real without bloating it. Future "read/write algorithm" research lives in user-supplied hooks — no core changes.

## Worker class extension (small, backward-compatible)

`worker/worker.py` adds one optional parameter:

```python
class Worker:
    def __init__(
        self,
        agent: BaseAgent,
        role: Role | RoleSelector,
        tools: ToolsetFactory,
        env: Environment,
        workboard: MemoryPort,
        agent_memory: MemoryPort | None = None,   # NEW
    ):
        ...
```

When `agent_memory` is provided, `read_scratch` / `write_scratch` tools are framework-injected (analogous to how `read_workboard` / `edit_workboard` are injected from `workboard`). When `None`, no scratch tools — milestone-1 behavior unchanged.

## The driver loop

`scenarios/gaussian_squeeze/driver.py` orchestrates T timesteps:

```python
def run_episode(N: int, T: int, mu: float, sigma: float, ...) -> list[dict]:
    workspace = Path("workspace/gs")
    workspace.mkdir(parents=True, exist_ok=True)
    workboard = MarkdownMemory(workspace / ".workboard.md")
    orch_log  = MarkdownMemory(workspace / ".orchestrator-log.md", persistent=True)
    scratches = [MarkdownMemory(workspace / f".agent-{i}.md", persistent=True) for i in range(N)]
    llm = LiteLLM()

    def worker_factory(role, wb, agent_id):
        return Worker(
            agent=ReactAgent(
                llm=LiteLLM(),
                max_steps=8,
                pre_step_hook=inject_workboard_on_start(wb),
            ),
            role=role,
            tools=gs_toolset,
            env=LocalEnv(root=workspace),
            workboard=wb,
            agent_memory=scratches[agent_id],
        )

    strategy = GSStrategy(llm=llm, n_agents=N, log_memory=orch_log)
    orch = Orchestrator(
        llm=llm,
        worker_factory=lambda role, wb: worker_factory(role, wb, _next_agent_id()),
        workboard=workboard,
        decompose_strategy=strategy,
        log_memory=orch_log,
        max_parallel=N,
    )

    rows = []
    for t in range(T):
        out = orch.run(f"timestep {t}")
        actions = _parse_actions(out)              # extract a_i from aggregated output
        x = sum(actions)
        reward = mu * 0  # placeholder; computed from game.G
        rows.append({"t": t, "actions": actions, "x": x, "reward": reward})
    return rows
```

(The agent_id threading through `worker_factory` is a known wart — see Open Question 1.)

## What is exercised end-to-end

After milestone 2, the demo proves:

- ✅ Orchestrator's `DecomposeStrategy` interface drives a real, non-trivial decomposition.
- ✅ Three-tier memory carries the load: orchestrator history (orch_log), per-step coordination (workboard), per-agent calibration (agent_scratch).
- ✅ Per-agent memory injection works through the new `agent_memory` parameter.
- ✅ Pre/post step hooks let users splice in arbitrary read/write logic.
- ✅ Convergence: a `T=20`-step run produces a sequence where `|x - μ|` shrinks (or at least: the orchestrator's μ_hat tracks μ).

## Delete / Preserve / New

**No deletes** in this milestone — strictly additive.

**Preserve** (untouched): everything from milestone 1's "preserve" list, plus all milestone-1 worker/orchestrator/memory/env files.

**New**:
- `worker/hooks.py` — `StepInfo` dataclass + 3 hooks above
- `worker/scratch.py` — `make_scratch_tools(memory)` (analogous to `make_workboard_tools`)
- `scenarios/__init__.py`
- `scenarios/gaussian_squeeze/__init__.py`
- `scenarios/gaussian_squeeze/game.py` — `G(x, mu, sigma)`, parameter dataclass
- `scenarios/gaussian_squeeze/strategy.py` — `GSStrategy` (DecomposeStrategy)
- `scenarios/gaussian_squeeze/role.py` — `GS_PLAYER` Role
- `scenarios/gaussian_squeeze/tools.py` — `make_gs_toolset(env, action_box)` returning `commit_action`
- `scenarios/gaussian_squeeze/driver.py` — episode runner
- tests for: `game.py` (numerical), `strategy.py` (with FakeLLM), `worker` extended (agent_memory), `hooks.py` (each of the three)

**Modify (small, backward-compatible)**:
- `worker/worker.py` — add `agent_memory` parameter, inject scratch tools when set
- `worker/react.py` — add `pre_step_hook` / `post_step_hook` parameters; thread `StepInfo` through the loop

## Open Questions (resolved during planning)

1. **agent_id threading.** The `worker_factory(role, workboard)` signature can't see "which agent are we creating?" for picking the right scratch. Either widen the factory signature, change Orchestrator to pass `Subtask` to factory, or use a closure + counter (current driver wart). Likely answer: extend factory to `worker_factory(role, workboard, subtask)`, since the Subtask carries `index`.

2. **commit_action as final-answer encoding.** Workers need to both (a) write their commit to the workboard for peers and (b) return their action as the final answer that orchestrator aggregates. `commit_action` should do both: write to workboard, and either trigger a synthetic `final` or instruct the worker via observation to call its final response next. Plan must specify exactly.

3. **Hook safety.** Should hook exceptions abort the worker, or be logged as warnings and ignored? Default to logging + ignore (don't crash a worker because a debug hook misbehaved), but make it configurable.

These three are implementation-level — listed so the plan task author can decide explicitly.

## Testing

All new code is unit-tested with `FakeLLM`. No real LLM calls in CI.

- `test_game.py` — `G(x, μ, σ)` and bias arithmetic.
- `test_gs_strategy.py` — given a scripted FakeLLM and a fake orch_log, the strategy returns N Subtasks with valid τ in `[0..9]`.
- `test_worker_scratch.py` — Worker with `agent_memory` injects scratch tools; without it, scratch tools absent.
- `test_hooks.py` — each of the three hooks with a fake ReactAgent loop.
- `test_react_hooks.py` — pre_step hook returning modified messages takes effect; post_step hook receives populated StepInfo.

A single end-to-end smoke test (`scripts/gs_smoke.py`) runs `T=3, N=3` against the real LLM and asserts that orch_log has 3 timestep entries.
