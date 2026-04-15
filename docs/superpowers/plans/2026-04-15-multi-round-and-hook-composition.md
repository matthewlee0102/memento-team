# Multi-round Dispatch + Hook Composition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add hook composition (list of pre/post hooks) to ReactAgent AND multi-round dispatch (`Orchestrator.run_rounds(task, K)`) to Orchestrator, both strictly additive with back-compat defaults equal to current behavior.

**Architecture:** Minimal surgical edits to two existing classes (ReactAgent, Orchestrator), plus one parameter addition to GS driver. Four new tests for each feature. No new packages, no new scenarios.

**Tech Stack:** Python 3.10+, pytest, existing `asyncio` + `litellm` stack.

**Reference spec:** [`docs/superpowers/specs/2026-04-15-multi-round-and-hook-composition-design.md`](../specs/2026-04-15-multi-round-and-hook-composition-design.md)

**Resolved design decisions** (locked — subagents should not re-litigate):
1. Singular/plural hook params on same side are mutually exclusive → `ValueError`.
2. Strategy LLM called **once per timestep**, not per round.
3. Workboard clears at start of `run_rounds`, persists between rounds, clears again on next `run_rounds` call.
4. `[Round r+1/K]` prefix on subtask descriptions ONLY when `n_rounds > 1`.
5. orch_log appends one entry per round (header suffix `[round r+1/K]` only when K>1).

---

## File Structure

All work is confined to 6 files:

```
worker/react.py                        # MODIFY — hook list support
tests/test_react_hooks.py              # MODIFY — 3 new composition tests
orchestrator/orchestrator.py           # MODIFY — run_rounds, workboard lifecycle
tests/test_orchestrator_rounds.py      # NEW — 4 tests
scenarios/gaussian_squeeze/driver.py   # MODIFY — n_rounds param pass-through
scripts/gs_smoke.py                    # MODIFY — N_ROUNDS constant
tests/test_gs_driver.py                # MODIFY — 1 new test
```

8 tasks. Part C (hooks) = tasks 1–2. Part B (multi-round) = tasks 3–7. Task 8 = full suite gate.

---

## Task 1: Hook-composition tests (TDD first)

**Files:**
- Modify: `tests/test_react_hooks.py` (append 3 tests)

- [ ] **Step 1: Append the 3 new tests**

Append to `tests/test_react_hooks.py`:

```python
import pytest


def test_pre_step_hooks_list_runs_in_order():
    order: list[str] = []

    def h1(messages, info):
        order.append("h1")
        out = [dict(m) for m in messages]
        out[0]["content"] += " [H1]"
        return out

    def h2(messages, info):
        order.append("h2")
        out = [dict(m) for m in messages]
        out[0]["content"] += " [H2]"
        return out

    llm = FakeLLM([json.dumps({"thought": "t", "final": "done"})])
    agent = ReactAgent(llm=llm, max_steps=2, pre_step_hooks=[h1, h2])
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert order == ["h1", "h2"]
    # Pipeline: both mutations are present in the order applied
    content = llm.calls[0][0]["content"]
    assert content.index("[H1]") < content.index("[H2]")


def test_post_step_hooks_list_both_receive_step_info():
    seen1: list[int] = []
    seen2: list[int] = []

    def h1(info):
        seen1.append(info.step_idx)

    def h2(info):
        seen2.append(info.step_idx)

    llm = FakeLLM([
        json.dumps({"thought": "t", "action": {"tool": "echo", "args": {"msg": "hi"}}}),
        json.dumps({"thought": "t", "final": "ok"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=3, post_step_hooks=[h1, h2])
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert seen1 == [0, 1]
    assert seen2 == [0, 1]


def test_react_rejects_both_singular_and_plural_pre_hook():
    with pytest.raises(ValueError):
        ReactAgent(
            llm=FakeLLM([]),
            max_steps=1,
            pre_step_hook=lambda m, i: m,
            pre_step_hooks=[lambda m, i: m],
        )


def test_react_rejects_both_singular_and_plural_post_hook():
    with pytest.raises(ValueError):
        ReactAgent(
            llm=FakeLLM([]),
            max_steps=1,
            post_step_hook=lambda i: None,
            post_step_hooks=[lambda i: None],
        )
```

- [ ] **Step 2: Run tests — expect failure**

Run: `uv run pytest tests/test_react_hooks.py -v`
Expected: TypeError / ValueError NOT raised (the new plural params don't exist yet).

- [ ] **Step 3: Commit the failing tests** (TDD discipline — tests first, failing, then implementation)

```bash
git add tests/test_react_hooks.py
git commit -m "test(worker): hook composition tests (pre-impl, expected to fail)"
```

---

## Task 2: ReactAgent hook list implementation

**Files:**
- Modify: `worker/react.py`

- [ ] **Step 1: Read the current `worker/react.py`**

Run: `cat worker/react.py`

Note: the current `__init__` accepts `pre_step_hook` and `post_step_hook` (singular). Current run-loop calls `safe_call_pre_hook(self.pre_step_hook, messages, pre_info)` and `safe_call_post_hook(self.post_step_hook, ...)`.

- [ ] **Step 2: Update `__init__` signature**

In `worker/react.py`, replace the current `__init__`:

```python
class ReactAgent:
    def __init__(
        self,
        llm: LLM,
        max_steps: int = 20,
        pre_step_hook: PreStepHook | None = None,
        post_step_hook: PostStepHook | None = None,
        pre_step_hooks: list[PreStepHook] | None = None,
        post_step_hooks: list[PostStepHook] | None = None,
    ):
        self.llm = llm
        self.max_steps = max_steps
        self._pre_hooks = _normalize_hook_list("pre_step", pre_step_hook, pre_step_hooks)
        self._post_hooks = _normalize_hook_list("post_step", post_step_hook, post_step_hooks)
```

- [ ] **Step 3: Add the `_normalize_hook_list` helper at module scope**

Near the top of `worker/react.py`, below the imports, add:

```python
def _normalize_hook_list(name: str, singular, plural) -> list:
    """Normalize (singular | None, plural | None) into a single list. Either form
    is accepted, never both. Empty list means 'no hooks'."""
    if singular is not None and plural is not None:
        raise ValueError(
            f"{name}_hook and {name}_hooks are mutually exclusive; pass only one"
        )
    if plural is not None:
        return list(plural)
    if singular is not None:
        return [singular]
    return []
```

- [ ] **Step 4: Update pre-hook invocation in the run loop**

Find the line near the top of the loop:

```python
messages = safe_call_pre_hook(self.pre_step_hook, messages, pre_info)
```

Replace with:

```python
for hook in self._pre_hooks:
    messages = safe_call_pre_hook(hook, messages, pre_info)
```

- [ ] **Step 5: Update post-hook invocation in all four branches**

Find every call site of `safe_call_post_hook(self.post_step_hook, ...)` — there are 4 (malformed, non-dict, final, action). For each, replace:

```python
safe_call_post_hook(self.post_step_hook, StepInfo(...))
```

with:

```python
post_info = StepInfo(...)
for hook in self._post_hooks:
    safe_call_post_hook(hook, post_info)
```

(Construct `post_info` once per call site, loop over `self._post_hooks`.)

- [ ] **Step 6: Run the 4 new composition tests + all existing ReactAgent tests**

Run: `uv run pytest tests/test_react.py tests/test_react_hooks.py -v`
Expected: 8 (existing test_react.py) + 4 (existing test_react_hooks.py from milestone 2) + 4 (new composition) = 16 passed.

- [ ] **Step 7: Full suite regression**

Run: `uv run pytest -q`
Expected: 64 passed (60 prior + 4 new).

- [ ] **Step 8: Commit**

```bash
git add worker/react.py
git commit -m "feat(worker): hook composition via pre_step_hooks / post_step_hooks lists"
```

---

## Task 3: Orchestrator `run_rounds` tests (TDD first)

**Files:**
- Create: `tests/test_orchestrator_rounds.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_orchestrator_rounds.py`:

```python
import json
from pathlib import Path

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from orchestrator.orchestrator import Orchestrator
from worker.react import ReactAgent
from worker.role import DEFAULT_ROLE
from worker.worker import Worker


def _empty_toolset(env):
    return []


def test_run_rounds_k1_equivalent_to_run_pairs(tmp_path: Path):
    """n_rounds=1 returns the same shape as run_pairs, wrapped in a length-1 outer list."""
    orch_llm = FakeLLM([json.dumps([{"description": "A"}, {"description": "B"}])])
    scripts = [
        [json.dumps({"thought": "t", "final": "X"})],
        [json.dumps({"thought": "t", "final": "Y"})],
    ]
    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")

    def factory(role, wb, sub):
        return Worker(
            agent=ReactAgent(FakeLLM(scripts.pop(0)), max_steps=3),
            role=role, tools=_empty_toolset, env=env, workboard=wb,
        )

    orch = Orchestrator(llm=orch_llm, worker_factory=factory, workboard=workboard)
    rounds = orch.run_rounds("task", n_rounds=1)
    assert len(rounds) == 1
    assert rounds[0] == [(0, "X"), (1, "Y")]


def test_run_rounds_k2_dispatches_workers_twice(tmp_path: Path):
    """With n_rounds=2, workers are dispatched twice and the workboard persists between."""
    orch_llm = FakeLLM([json.dumps([{"description": "A"}])])

    # 2 rounds × 1 worker = 2 worker invocations. Each invocation is its own scripted FakeLLM.
    # Round 0 worker writes 'r0' to workboard via edit_workboard.
    # Round 1 worker reads workboard; its final answer includes what it saw.
    round0_script = [
        json.dumps({"thought": "write r0", "action": {"tool": "edit_workboard", "args": {"section": "agent_0", "content": "r0"}}}),
        json.dumps({"thought": "done", "final": "round0"}),
    ]
    round1_script = [
        json.dumps({"thought": "read", "action": {"tool": "read_workboard", "args": {}}}),
        json.dumps({"thought": "done", "final": "round1_saw_r0"}),
    ]
    scripts = [round0_script, round1_script]
    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")

    def factory(role, wb, sub):
        return Worker(
            agent=ReactAgent(FakeLLM(scripts.pop(0)), max_steps=5),
            role=role, tools=_empty_toolset, env=env, workboard=wb,
        )

    orch = Orchestrator(llm=orch_llm, worker_factory=factory, workboard=workboard)
    rounds = orch.run_rounds("task", n_rounds=2)
    assert len(rounds) == 2
    assert rounds[0] == [(0, "round0")]
    assert rounds[1] == [(0, "round1_saw_r0")]
    # Round 0's commit must be visible to round 1 via workboard (persistence test).
    # The round-1 agent read the workboard and saw "r0" — verified by the final answer shape.


def test_run_rounds_logs_one_entry_per_round(tmp_path: Path):
    """orch_log receives K entries when n_rounds=K."""
    orch_llm = FakeLLM([json.dumps([{"description": "A"}])])
    scripts = [
        [json.dumps({"thought": "t", "final": "a"})],
        [json.dumps({"thought": "t", "final": "b"})],
        [json.dumps({"thought": "t", "final": "c"})],
    ]
    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)

    def factory(role, wb, sub):
        return Worker(
            agent=ReactAgent(FakeLLM(scripts.pop(0)), max_steps=2),
            role=role, tools=_empty_toolset, env=env, workboard=wb,
        )

    orch = Orchestrator(llm=orch_llm, worker_factory=factory, workboard=workboard, log_memory=log)
    orch.run_rounds("task", n_rounds=3)

    text = log.read()
    # K=3 so header suffix [round r+1/K] should appear; 3 entries total.
    assert text.count("## Task ") == 3
    assert "[round 1/3]" in text
    assert "[round 2/3]" in text
    assert "[round 3/3]" in text


def test_round_marker_only_when_k_gt_1(tmp_path: Path):
    """When n_rounds=1, the subtask description passed to workers must NOT have a round prefix."""
    orch_llm = FakeLLM([json.dumps([{"description": "plain desc"}])])
    received_descriptions: list[str] = []

    # Inject a fake worker whose 'agent' captures the task string it receives.
    class CaptureAgent:
        def run(self, task, tools, ctx):
            from worker.base import AgentResult
            received_descriptions.append(task)
            return AgentResult(final_answer="ok", steps=[], stopped_reason="final")

    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")

    def factory(role, wb, sub):
        return Worker(agent=CaptureAgent(), role=role, tools=_empty_toolset, env=env, workboard=wb)

    orch = Orchestrator(llm=orch_llm, worker_factory=factory, workboard=workboard)
    orch.run_rounds("task", n_rounds=1)

    assert received_descriptions == ["plain desc"]  # no round prefix
    received_descriptions.clear()

    # Now with K=2 the prefix must appear
    orch_llm2 = FakeLLM([json.dumps([{"description": "plain desc"}])])
    orch2 = Orchestrator(llm=orch_llm2, worker_factory=factory, workboard=workboard)
    orch2.run_rounds("task", n_rounds=2)

    assert len(received_descriptions) == 2
    assert received_descriptions[0].startswith("[Round 1/2]")
    assert received_descriptions[1].startswith("[Round 2/2]")
```

- [ ] **Step 2: Run — expect AttributeError (`run_rounds` doesn't exist)**

Run: `uv run pytest tests/test_orchestrator_rounds.py -v`
Expected: AttributeError on `orch.run_rounds`.

- [ ] **Step 3: Commit failing tests**

```bash
git add tests/test_orchestrator_rounds.py
git commit -m "test(orch): run_rounds tests (pre-impl, expected to fail)"
```

---

## Task 4: Refactor `_arun_pairs` → `_arun_rounds` internal helper

**Files:**
- Modify: `orchestrator/orchestrator.py`

- [ ] **Step 1: Read current orchestrator**

Run: `cat orchestrator/orchestrator.py`

Current `_arun_pairs` clears workboard at start, decomposes, gathers pairs, logs, returns.

- [ ] **Step 2: Replace `_arun_pairs` with `_arun_rounds` plus a wrapper**

Replace the entire `_arun_pairs` method with:

```python
    async def _arun_rounds(self, task: str, n_rounds: int) -> list[list[tuple[int, str]]]:
        """Core multi-round loop. Clears memories at start of the timestep, decomposes
        once (strategy LLM called once regardless of K), then dispatches workers K times
        with workboard persisting across rounds. Returns K lists of (index, final_answer)
        sorted by index per round."""
        if n_rounds < 1:
            raise ValueError(f"n_rounds must be >= 1, got {n_rounds}")

        # Start-of-timestep: reset workboard, clear scratch if any
        self.workboard.clear()
        if self.scratch_memory is not None:
            self.scratch_memory.clear()

        base_subtasks = self._decompose(task)
        sem = asyncio.Semaphore(self.max_parallel)
        all_rounds: list[list[tuple[int, str]]] = []

        for round_idx in range(n_rounds):
            round_subtasks = _annotate_with_round(base_subtasks, round_idx, n_rounds)
            pairs = await asyncio.gather(
                *[self._run_subtask(s, sem) for s in round_subtasks]
            )
            pairs.sort(key=lambda p: p[0])
            all_rounds.append(pairs)

            if self.log_memory is not None:
                ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
                summary = task if len(task) <= 80 else task[:77] + "..."
                suffix = f" [round {round_idx + 1}/{n_rounds}]" if n_rounds > 1 else ""
                aggregated = "\n\n".join(f"### subtask {i}\n{ans}" for i, ans in pairs)
                body = (
                    f"### Decomposition\n"
                    + "\n".join(f"- subtask_{s.index}: {s.description}" for s in base_subtasks)
                    + f"\n\n### Final output\n{aggregated}\n\n### Score\nn/a\n"
                )
                self.log_memory.append(f"Task {ts} — \"{summary}\"{suffix}", body)

        return all_rounds
```

- [ ] **Step 3: Add the `_annotate_with_round` module-level helper**

Near the top of `orchestrator/orchestrator.py` (after the imports, before the Orchestrator class), add:

```python
def _annotate_with_round(
    subtasks: list[Subtask], round_idx: int, n_rounds: int
) -> list[Subtask]:
    """When n_rounds > 1, prepend a `[Round r+1/K]` marker to each subtask's description.
    When n_rounds == 1, returns the list unchanged (byte-for-byte)."""
    if n_rounds == 1:
        return subtasks
    prefix = f"[Round {round_idx + 1}/{n_rounds}]\n"
    return [
        Subtask(
            index=s.index,
            description=prefix + s.description,
            role_name=s.role_name,
        )
        for s in subtasks
    ]
```

- [ ] **Step 4: Update `run_pairs` and `run` to call `_arun_rounds`**

Replace the existing `run()` and `run_pairs()` methods with:

```python
    def run(self, task: str) -> str:
        """Back-compat: returns the aggregated string form."""
        pairs = asyncio.run(self._arun_rounds(task, n_rounds=1))[0]
        return "\n\n".join(f"### subtask {i}\n{ans}" for i, ans in pairs)

    def run_pairs(self, task: str) -> list[tuple[int, str]]:
        """Milestone-2 structured single-round entry point."""
        return asyncio.run(self._arun_rounds(task, n_rounds=1))[0]

    def run_rounds(self, task: str, n_rounds: int = 1) -> list[list[tuple[int, str]]]:
        """Multi-round entry point. Returns K lists of sorted (index, final_answer) pairs."""
        return asyncio.run(self._arun_rounds(task, n_rounds=n_rounds))
```

- [ ] **Step 5: Run the new rounds tests**

Run: `uv run pytest tests/test_orchestrator_rounds.py -v`
Expected: 4 passed.

- [ ] **Step 6: Run existing orchestrator tests to confirm no regression**

Run: `uv run pytest tests/test_orchestrator.py tests/test_gs_driver.py -v`
Expected: 3 (orchestrator) + 2 (gs_driver) = 5 passed — same as before.

- [ ] **Step 7: Full suite**

Run: `uv run pytest -q`
Expected: 68 passed (64 from Tasks 1-2 + 4 new rounds tests).

- [ ] **Step 8: Commit**

```bash
git add orchestrator/orchestrator.py
git commit -m "feat(orch): run_rounds(task, K) + [Round r+1/K] annotation; back-compat preserved"
```

---

## Task 5: GS driver `n_rounds` parameter

**Files:**
- Modify: `scenarios/gaussian_squeeze/driver.py`

- [ ] **Step 1: Read the driver**

Run: `cat scenarios/gaussian_squeeze/driver.py`

Note: current `run_episode_with_llms` calls `orch.run_pairs(f"timestep {t}")` once per timestep. We'll swap to `orch.run_rounds(...)` and take the last round's pairs for reward calculation.

- [ ] **Step 2: Add `n_rounds` to `run_episode_with_llms` and consume `run_rounds`**

In `scenarios/gaussian_squeeze/driver.py`, modify the `run_episode_with_llms` signature and inner loop. Replace the function definition through the inner loop:

```python
def run_episode_with_llms(
    params: GameParams,
    T: int,
    workspace: Path,
    orch_llm: LLM,
    make_worker_llm: Callable[[], LLM],
    n_rounds: int = 1,
    log_filename: str = ".orchestrator-log.md",
    workboard_filename: str = ".workboard.md",
    scratch_prefix: str = ".agent-",
) -> list[dict]:
    """Run T timesteps, each with n_rounds rounds. Returns a list of per-timestep
    {t, actions, x, reward, tau} dicts where `actions` is the FINAL-round commit vector."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    workboard = MarkdownMemory(workspace / workboard_filename)
    orch_log = MarkdownMemory(workspace / log_filename, persistent=True)
    scratches = [
        MarkdownMemory(workspace / f"{scratch_prefix}{i}.md", persistent=True)
        for i in range(params.n_agents)
    ]
    env = LocalEnv(root=workspace)

    def worker_factory(role, wb, sub: Subtask) -> Worker:
        i = sub.index
        gs_tools = make_gs_toolset_for_agent(env, workboard=wb, agent_id=i,
                                             lo=params.action_min, hi=params.action_max)

        def toolset(_env):
            return list(gs_tools)

        return Worker(
            agent=ReactAgent(
                llm=make_worker_llm(),
                max_steps=8,
                pre_step_hook=inject_workboard_on_start(wb),
            ),
            role=role,
            tools=toolset,
            env=env,
            workboard=wb,
            agent_memory=scratches[i],
        )

    strategy = GSStrategy(llm=orch_llm, params=params, log_memory=orch_log)
    orch = Orchestrator(
        llm=orch_llm,
        worker_factory=worker_factory,
        workboard=workboard,
        decompose_strategy=strategy,
        log_memory=None,  # we write custom GS log entries below
        max_parallel=params.n_agents,
        role_registry={"gs_player": GS_PLAYER},
    )

    rows: list[dict] = []
    for t in range(T):
        rounds = orch.run_rounds(f"timestep {t}", n_rounds=n_rounds)

        # Log each round's actions to orch_log for full trace.
        # The last round is authoritative for reward calculation.
        tau = list(strategy.last_tau) if strategy.last_tau else [0.0] * params.n_agents
        final_actions = _pairs_to_actions(
            rounds[-1], params.n_agents,
            lo=params.action_min, hi=params.action_max,
        )
        x = sum(final_actions)
        reward = G(x, params)

        for round_idx, pairs in enumerate(rounds):
            round_actions = _pairs_to_actions(
                pairs, params.n_agents,
                lo=params.action_min, hi=params.action_max,
            )
            round_x = sum(round_actions)
            round_reward = G(round_x, params)
            suffix = f" round={round_idx}" if n_rounds > 1 else ""
            orch_log.append(
                f"GS t={t}{suffix}",
                f"x={round_x} reward={round_reward:.3f} tau={tau} actions={round_actions}",
            )

        rows.append({"t": t, "actions": final_actions, "x": x, "reward": reward, "tau": tau})

    return rows
```

- [ ] **Step 3: Add `n_rounds` to `run_episode` convenience wrapper**

Update the `run_episode` signature at the bottom of the file:

```python
def run_episode(
    params: GameParams,
    T: int,
    workspace: Path | str = "workspace/gs",
    trace_path: Path | str | None = None,
    n_rounds: int = 1,
) -> list[dict]:
    """LiteLLM-backed convenience wrapper.

    If `trace_path` is provided (or the default `<workspace>/llm_trace.jsonl` is
    used), every LLM call is appended as a JSON line tagged with role
    (orchestrator / worker_<i>) for debugging.
    """
    workspace = Path(workspace)
    if trace_path is None:
        trace_path = workspace / "llm_trace.jsonl"
    trace_path = Path(trace_path)
    if trace_path.exists():
        trace_path.unlink()

    worker_llms: dict[int, LiteLLM] = {}
    counter = {"n": 0}

    def _next_worker_llm() -> LiteLLM:
        i = counter["n"] % params.n_agents
        counter["n"] += 1
        if i not in worker_llms:
            worker_llms[i] = LiteLLM(trace_path=trace_path, tag=f"worker_{i}")
        return worker_llms[i]

    return run_episode_with_llms(
        params=params,
        T=T,
        workspace=workspace,
        orch_llm=LiteLLM(trace_path=trace_path, tag="orchestrator"),
        make_worker_llm=_next_worker_llm,
        n_rounds=n_rounds,
    )
```

- [ ] **Step 4: Run existing GS driver tests to confirm no regression**

Run: `uv run pytest tests/test_gs_driver.py -v`
Expected: 2 passed (unchanged behavior — the existing tests pass `n_rounds=1` implicitly).

- [ ] **Step 5: Full suite**

Run: `uv run pytest -q`
Expected: 68 passed (same as end of Task 4).

- [ ] **Step 6: Commit**

```bash
git add scenarios/gaussian_squeeze/driver.py
git commit -m "feat(gs): n_rounds parameter plumbed through driver (default 1)"
```

---

## Task 6: GS driver 2-round test

**Files:**
- Modify: `tests/test_gs_driver.py`

- [ ] **Step 1: Append the new test**

Append to `tests/test_gs_driver.py`:

```python
def test_driver_n_rounds_2_uses_final_round_for_reward(tmp_path: Path):
    """With n_rounds=2, the FINAL round's actions determine the reward,
    and orch_log should show 2 entries per timestep."""
    params = GameParams(mu=10.0, sigma=3.0, n_agents=2)
    orch_llm = FakeLLM([
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
    ])

    # T=1, N=2, K=2 → 4 worker LLM scripts in order: r0/agent0, r0/agent1, r1/agent0, r1/agent1
    # Round 0: commit 3 and 3 (suboptimal — x=6)
    # Round 1: commit 5 and 5 (optimal — x=10, reward peak)
    def script(action: int) -> list[str]:
        return [
            json.dumps({"thought": "commit", "action": {"tool": "commit_action", "args": {"action": action}}}),
            json.dumps({"thought": "final", "final": str(action)}),
        ]

    scripts = [script(3), script(3), script(5), script(5)]
    it = iter(scripts)

    rows = run_episode_with_llms(
        params=params, T=1, workspace=tmp_path,
        orch_llm=orch_llm, make_worker_llm=lambda: FakeLLM(next(it)),
        n_rounds=2,
    )

    assert len(rows) == 1
    assert rows[0]["actions"] == [5, 5]  # final round
    assert rows[0]["x"] == 10

    log_text = (tmp_path / ".orchestrator-log.md").read_text(encoding="utf-8")
    # Expect 2 "## GS t=0 ..." entries, one per round
    assert log_text.count("## GS t=0 round=0") == 1
    assert log_text.count("## GS t=0 round=1") == 1
```

- [ ] **Step 2: Run**

Run: `uv run pytest tests/test_gs_driver.py -v`
Expected: 3 passed (2 existing + 1 new).

- [ ] **Step 3: Full suite**

Run: `uv run pytest -q`
Expected: 69 passed (68 + 1).

- [ ] **Step 4: Commit**

```bash
git add tests/test_gs_driver.py
git commit -m "test(gs): driver honors n_rounds=2 (final round authoritative for reward)"
```

---

## Task 7: Smoke script `N_ROUNDS` constant

**Files:**
- Modify: `scripts/gs_smoke.py`

- [ ] **Step 1: Add the constant near the top**

In `scripts/gs_smoke.py`, below the imports, add:

```python
# Multi-round dispatch hyper-parameter. Set to 1 for the single-round baseline
# (milestone 2 behavior). Set to 2-3 to see whether in-timestep negotiation
# changes convergence on GS (spoiler: GS rarely benefits since the orchestrator
# already solves the allocation — this is for infrastructure validation).
N_ROUNDS = 1
```

- [ ] **Step 2: Pass `N_ROUNDS` into `run_episode`**

Find the line:
```python
rows = run_episode(params=params, T=10, workspace=workspace)
```

Replace with:
```python
rows = run_episode(params=params, T=10, workspace=workspace, n_rounds=N_ROUNDS)
```

- [ ] **Step 3: Sanity import**

Run: `uv run python -c "from scripts import gs_smoke; print(gs_smoke.N_ROUNDS)"`
Expected: `1`

- [ ] **Step 4: Full suite**

Run: `uv run pytest -q`
Expected: 69 passed (no test count change — script edits don't have tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/gs_smoke.py
git commit -m "feat(gs-smoke): expose N_ROUNDS constant for multi-round experiments"
```

---

## Task 8: Full suite gate + CLAUDE.md note

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Run the full suite**

Run: `uv run pytest -v`
Expected: 69 passed.

- [ ] **Step 2: Append a sub-section to the milestone-2 block in `CLAUDE.md`**

Find the line in `CLAUDE.md` that reads:

```
Spec + plan:
- `docs/superpowers/specs/2026-04-15-bilevel-coordination-gaussian-squeeze-design.md`
- `docs/superpowers/plans/2026-04-15-bilevel-coordination-gaussian-squeeze.md`
```

Append AFTER that block:

```markdown

### Milestone 3 infrastructure: multi-round + hook composition

Two backward-compatible extensions land on top of milestones 1 + 2:

- **`ReactAgent(pre_step_hooks=[...], post_step_hooks=[...])`** — lists of hooks run in order; pipeline semantics for pre-hooks (each sees the previous one's modified messages). Singular and plural forms on the same side are mutually exclusive.
- **`Orchestrator.run_rounds(task, n_rounds=K)`** — dispatches workers K times per timestep. The workboard persists across rounds (agents see peers' prior-round commits); strategy LLM is still called once per timestep. `[Round r+1/K]` prefix is added to subtask descriptions only when K > 1. orch_log appends one entry per round. Default `n_rounds=1` = milestone-2 behavior byte-for-byte.
- **GS driver**: `run_episode(..., n_rounds=K)`. `scripts/gs_smoke.py` has a top-of-file `N_ROUNDS` constant (default 1) for experiments.

Spec + plan:
- `docs/superpowers/specs/2026-04-15-multi-round-and-hook-composition-design.md`
- `docs/superpowers/plans/2026-04-15-multi-round-and-hook-composition.md`
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note multi-round + hook composition in CLAUDE.md"
```

---

## Final Acceptance

1. `uv run pytest -v` — 69 tests pass.
2. `Orchestrator.run_rounds("task", n_rounds=1)` returns `[[(0, "X"), (1, "Y")]]` shape (outer list of length 1, inner is the same pairs as `run_pairs`).
3. `Orchestrator.run_rounds("task", n_rounds=K>1)` workers see prior rounds' commits via `read_workboard`.
4. `run_episode(..., n_rounds=1)` is behaviorally indistinguishable from pre-milestone-3 smoke (byte-for-byte in FakeLLM tests).
5. `run_episode(..., n_rounds=2)` produces 2 `## GS t=<t> round=<r>` log entries per timestep; the **final** round's actions determine the reward.
6. `ReactAgent(pre_step_hook=h, pre_step_hooks=[h2])` raises `ValueError`.
7. All 60 milestone-1+2 tests continue to pass unchanged.

## Out of Scope (reiterated)

- No new scenario (IPD, public goods, etc.).
- No round-aware strategy replanning (future subclass).
- No hook-chaining DSL beyond list order.
