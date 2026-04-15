# Bilevel Coordination via Gaussian Squeeze — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the Gaussian Squeeze coordination scenario as the first non-trivial demonstration of the bilevel architecture: orchestrator-LLM allocates τ across N agents based on history, worker-LLMs execute their allocations using per-agent scratch self-models.

**Architecture:** Strictly additive on top of milestone-1 code. Adds `pre_step_hook` / `post_step_hook` to ReactAgent, an `agent_memory` parameter to Worker (auto-injects `read_scratch` / `write_scratch` tools when provided), three reference hook implementations, and a self-contained `scenarios/gaussian_squeeze/` package implementing the `DecomposeStrategy` interface.

**Tech Stack:** Python 3.10+, `pytest`, existing `litellm`/OpenRouter integration, `asyncio` for parallel dispatch (already wired in milestone 1).

**Reference spec:** [`docs/superpowers/specs/2026-04-15-bilevel-coordination-gaussian-squeeze-design.md`](../specs/2026-04-15-bilevel-coordination-gaussian-squeeze-design.md)

**Open-question resolutions** (decided here so subagents don't re-litigate):

1. **agent_id threading:** Change `WorkerFactory` signature from `(role, workboard) -> Worker` to `(role, workboard, subtask) -> Worker`. Drivers read `subtask.index` to pick the right scratch. Existing test_orchestrator.py factories updated in Task 5 of this plan.
2. **commit_action vs final_answer:** `commit_action(action: int)` writes to workboard AND returns `f"committed action {action}"`. Worker is then expected to issue `{"thought": ..., "final": str(action)}` next turn. Driver parses each per-subtask `final_answer` as `int(...)` to recover the joint action vector. Workboard serves *peer visibility*; final_answer serves *orchestrator aggregation*. Two channels, two consumers.
3. **Hook safety:** Hook exceptions are caught and logged to stderr (one-line warning); the worker continues. Hooks are infrastructure — they must not crash production runs because of debug instrumentation.

---

## File Structure

```
worker/
  hooks.py             # NEW — StepInfo + 3 reference hooks
  scratch.py           # NEW — make_scratch_tools(memory)
  worker.py            # MODIFY — add agent_memory param, inject scratch tools
  react.py             # MODIFY — add pre/post step hooks, thread StepInfo

orchestrator/
  orchestrator.py      # MODIFY — WorkerFactory now (role, workboard, subtask)

scenarios/
  __init__.py
  gaussian_squeeze/
    __init__.py
    game.py            # G(x, mu, sigma), GameParams, parse_actions
    role.py            # GS_PLAYER Role
    tools.py           # make_gs_toolset (commit_action)
    strategy.py        # GSStrategy implementing DecomposeStrategy
    driver.py          # run_episode(N, T, mu, sigma) loop

scripts/
  gs_smoke.py          # NEW — manual end-to-end (N=3, T=3) smoke test

tests/
  test_hooks.py
  test_react_hooks.py
  test_scratch.py
  test_worker_agent_memory.py
  test_orchestrator.py        # MODIFY — update factory signature in 2 tests
  test_gs_game.py
  test_gs_strategy.py
  test_gs_driver.py
```

13 tasks. Phase A (Tasks 1–5) extends the worker stack. Phase B (Tasks 6–10) builds the GS scenario. Phase C (Tasks 11–13) wires the smoke test, gates the suite, and documents.

---

## Task 1: `StepInfo` dataclass + `worker/hooks.py` module + 3 reference hooks

**Files:**
- Create: `worker/hooks.py`
- Test: `tests/test_hooks.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_hooks.py`:

```python
from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.hooks import (
    StepInfo,
    inject_workboard_on_start,
    inject_workboard_every_step,
    record_step_to_scratch,
    safe_call_pre_hook,
    safe_call_post_hook,
)


def _msgs():
    return [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "Task: do thing"},
    ]


def test_inject_workboard_on_start_only_step_zero(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "5")
    hook = inject_workboard_on_start(wb)

    msgs = hook(_msgs(), StepInfo(step_idx=0))
    assert "Current workboard" in msgs[0]["content"]
    assert "agent_0" in msgs[0]["content"]

    # Step 1 should pass through unchanged
    msgs2 = hook(_msgs(), StepInfo(step_idx=1))
    assert "Current workboard" not in msgs2[0]["content"]


def test_inject_workboard_every_step(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "5")
    hook = inject_workboard_every_step(wb)

    msgs0 = hook(_msgs(), StepInfo(step_idx=0))
    msgs5 = hook(_msgs(), StepInfo(step_idx=5))
    assert "Current workboard" in msgs0[0]["content"]
    assert "Current workboard" in msgs5[0]["content"]


def test_record_step_to_scratch_appends_one_line(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "scratch.md", persistent=True)
    hook = record_step_to_scratch(sc)

    info = StepInfo(
        step_idx=2,
        raw_response='{"thought":"t","action":{"tool":"x","args":{}}}',
        parsed_action={"tool": "x", "args": {}},
        observation="ok",
    )
    hook(info)
    assert "step 2" in sc.read()
    assert "tool=x" in sc.read()


def test_safe_call_pre_hook_swallows_exceptions(tmp_path: Path):
    def bad_hook(messages, info):
        raise RuntimeError("boom")

    msgs = _msgs()
    out = safe_call_pre_hook(bad_hook, msgs, StepInfo(step_idx=0))
    assert out == msgs  # falls back to original


def test_safe_call_post_hook_swallows_exceptions():
    def bad_hook(info):
        raise RuntimeError("boom")

    safe_call_post_hook(bad_hook, StepInfo(step_idx=0))  # no exception
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_hooks.py -v`

- [ ] **Step 3: Implement `worker/hooks.py`**

```python
"""Hook protocol + reference implementations for ReactAgent.

Hooks let users splice arbitrary read/write logic around each LLM call without
modifying the agent core. Pre-hooks see (messages, step_info) and return possibly-
modified messages. Post-hooks see a fully-populated step_info and return None
(side-effect only).
"""
import sys
from dataclasses import dataclass
from typing import Any, Callable

from memory.base import MemoryPort


@dataclass
class StepInfo:
    """Snapshot of one ReAct step. Pre-hook receives this with raw_response /
    parsed_action / observation = None. Post-hook receives a populated copy."""
    step_idx: int
    raw_response: str | None = None
    parsed_action: dict | None = None
    observation: str | None = None


PreStepHook = Callable[[list[dict], StepInfo], list[dict]]
PostStepHook = Callable[[StepInfo], None]


# ── Reference hooks ──────────────────────────────────────────────────────


def inject_workboard_on_start(workboard: MemoryPort) -> PreStepHook:
    """Pre-hook: on step_idx == 0 only, append a 'Current workboard:' block to the
    system message. Other steps pass through. Cheap, non-invasive context bootstrap."""

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        if info.step_idx != 0:
            return messages
        text = workboard.read().strip()
        if not text:
            return messages
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\nCurrent workboard:\n{text}"
        else:
            out.insert(0, {"role": "system", "content": f"Current workboard:\n{text}"})
        return out

    return hook


def inject_workboard_every_step(workboard: MemoryPort) -> PreStepHook:
    """Pre-hook: every step, append the latest workboard read to the system message.
    Reserved for heavy-coordination scenarios — pays token cost continuously."""

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = workboard.read().strip()
        if not text:
            return messages
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\nCurrent workboard:\n{text}"
        else:
            out.insert(0, {"role": "system", "content": f"Current workboard:\n{text}"})
        return out

    return hook


def record_step_to_scratch(scratch: MemoryPort) -> PostStepHook:
    """Post-hook: append a one-line summary of every step to the worker's scratch.
    Useful for debug/trace, not used by GS by default."""

    def hook(info: StepInfo) -> None:
        tool = (info.parsed_action or {}).get("tool")
        obs = (info.observation or "").splitlines()[0][:120] if info.observation else ""
        scratch.append(
            f"step {info.step_idx}",
            f"tool={tool} obs={obs}",
        )

    return hook


# ── Safe invocation helpers ──────────────────────────────────────────────


def safe_call_pre_hook(
    hook: PreStepHook | None, messages: list[dict], info: StepInfo
) -> list[dict]:
    """Call a pre-hook. On exception, log to stderr and return the original messages."""
    if hook is None:
        return messages
    try:
        return hook(messages, info)
    except Exception as e:  # noqa: BLE001 — hooks must never crash the worker
        print(f"warning: pre_step_hook raised {type(e).__name__}: {e}", file=sys.stderr)
        return messages


def safe_call_post_hook(hook: PostStepHook | None, info: StepInfo) -> None:
    """Call a post-hook. On exception, log to stderr and continue."""
    if hook is None:
        return
    try:
        hook(info)
    except Exception as e:  # noqa: BLE001
        print(f"warning: post_step_hook raised {type(e).__name__}: {e}", file=sys.stderr)
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_hooks.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/hooks.py tests/test_hooks.py
git commit -m "feat(worker): hook protocol (StepInfo) and three reference hooks"
```

---

## Task 2: ReactAgent gains pre/post step hooks

**Files:**
- Modify: `worker/react.py`
- Test: `tests/test_react_hooks.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_react_hooks.py`:

```python
import json

from orchestrator.llm import FakeLLM
from worker.base import AgentContext
from worker.hooks import StepInfo
from worker.react import ReactAgent
from worker.tool import Tool


def _echo_tool():
    return Tool(
        name="echo",
        description="echo",
        input_schema={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
        func=lambda msg: f"got:{msg}",
    )


def test_pre_step_hook_modifies_messages():
    captured: list[int] = []

    def hook(messages, info):
        captured.append(info.step_idx)
        # Append a marker to the system message
        out = [dict(m) for m in messages]
        out[0]["content"] += " [HOOKED]"
        return out

    llm = FakeLLM([json.dumps({"thought": "t", "final": "done"})])
    agent = ReactAgent(llm=llm, max_steps=2, pre_step_hook=hook)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert captured == [0]
    # Verify the LLM saw the modified system message
    assert "[HOOKED]" in llm.calls[0][0]["content"]


def test_post_step_hook_receives_populated_step_info():
    seen: list[StepInfo] = []

    def hook(info: StepInfo) -> None:
        seen.append(info)

    llm = FakeLLM([
        json.dumps({"thought": "t", "action": {"tool": "echo", "args": {"msg": "hi"}}}),
        json.dumps({"thought": "t", "final": "ok"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=3, post_step_hook=hook)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert len(seen) == 2
    assert seen[0].step_idx == 0
    assert seen[0].parsed_action == {"tool": "echo", "args": {"msg": "hi"}}
    assert seen[0].observation is not None
    assert "got:hi" in seen[0].observation
    assert seen[1].step_idx == 1
    assert seen[1].parsed_action is None  # final-only step


def test_pre_step_hook_exception_does_not_crash():
    def bad(messages, info):
        raise RuntimeError("boom")

    llm = FakeLLM([json.dumps({"thought": "t", "final": "ok"})])
    agent = ReactAgent(llm=llm, max_steps=2, pre_step_hook=bad)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "ok"


def test_post_step_hook_exception_does_not_crash():
    def bad(info):
        raise RuntimeError("boom")

    llm = FakeLLM([json.dumps({"thought": "t", "final": "ok"})])
    agent = ReactAgent(llm=llm, max_steps=2, post_step_hook=bad)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "ok"
```

- [ ] **Step 2: Run — expect failures**

Run: `uv run pytest tests/test_react_hooks.py -v`
Expected: TypeError (ReactAgent doesn't accept pre/post hook params).

- [ ] **Step 3: Read the current `worker/react.py`** (so the edit context is clear)

Run: `cat worker/react.py | head -120`

- [ ] **Step 4: Modify `worker/react.py`** to accept and dispatch hooks.

The key edit points are:
1. Add `pre_step_hook` and `post_step_hook` to `__init__`.
2. In the loop, **before** `self.llm.complete(messages)`, call `safe_call_pre_hook(self.pre_step_hook, messages, StepInfo(step_idx=step))`.
3. After parsing + tool dispatch, call `safe_call_post_hook(self.post_step_hook, populated_info)`.

Update the imports at the top:

```python
from worker.hooks import (
    PreStepHook, PostStepHook, StepInfo,
    safe_call_pre_hook, safe_call_post_hook,
)
```

Replace the existing `__init__`:

```python
class ReactAgent:
    def __init__(
        self,
        llm: LLM,
        max_steps: int = 20,
        pre_step_hook: PreStepHook | None = None,
        post_step_hook: PostStepHook | None = None,
    ):
        self.llm = llm
        self.max_steps = max_steps
        self.pre_step_hook = pre_step_hook
        self.post_step_hook = post_step_hook
```

In the `run` method, locate the `for _ in range(self.max_steps):` loop. Replace with `for step in range(self.max_steps):` so we have an index, then weave hooks in. The full updated loop body:

```python
for step in range(self.max_steps):
    # Pre-step hook (input mutation)
    pre_info = StepInfo(step_idx=step)
    messages = safe_call_pre_hook(self.pre_step_hook, messages, pre_info)

    resp = self.llm.complete(messages)
    raw = resp.content.strip()
    parsed, err = _safe_json_loads(raw)

    # ... existing branches: malformed JSON, non-dict, final, action ...
    # Each branch builds `step_dict` and `observation` exactly as before.
    # At the end of the branch, BEFORE the `continue` or `return`, call:
    #   safe_call_post_hook(self.post_step_hook, StepInfo(
    #       step_idx=step, raw_response=raw,
    #       parsed_action=<the action dict or None>,
    #       observation=<the observation text or None>,
    #   ))
```

Concretely, after each branch's `steps.append(...)` and `messages.append(...)` calls, but **before** any `continue` or `return AgentResult(...)`, add the post-hook call. For the `final` branch, call post-hook then return. For the `max_steps` exit at the bottom, no post-hook call (no step happened beyond the cap).

Here is one concrete branch as a template (the `final` branch):

```python
if "final" in parsed:
    steps.append({
        "thought": thought, "action": None, "observation": None,
        "raw": raw, "final": parsed["final"],
    })
    safe_call_post_hook(self.post_step_hook, StepInfo(
        step_idx=step, raw_response=raw,
        parsed_action=None, observation=None,
    ))
    return AgentResult(
        final_answer=str(parsed["final"]),
        steps=steps,
        stopped_reason="final",
    )
```

Apply the same pattern to: malformed-JSON branch, non-dict branch, action branch (both unknown-tool and tool-success/error sub-cases). For action-branch post-hook, set `parsed_action=action` and `observation=observation`. For malformed/non-dict, set `parsed_action=None`, `observation=observation`.

- [ ] **Step 5: Run new tests + regression**

Run: `uv run pytest tests/test_react.py tests/test_react_hooks.py -v`
Expected: 8 (existing) + 4 (new) = 12 passed.

- [ ] **Step 6: Run full suite**

Run: `uv run pytest -q`
Expected: 35 passed (31 milestone-1 + 4 hook tests, with the +5 from Task 1 already in).

Wait — Task 1 added 5 tests, Task 2 adds 4 more. Total = 31 + 5 + 4 = 40 passed.

- [ ] **Step 7: Commit**

```bash
git add worker/react.py tests/test_react_hooks.py
git commit -m "feat(worker): pre/post step hooks on ReactAgent (safe-failing)"
```

---

## Task 3: scratch tools (`worker/scratch.py`)

**Files:**
- Create: `worker/scratch.py`
- Test: `tests/test_scratch.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_scratch.py`:

```python
from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.scratch import make_scratch_tools


def test_scratch_tools_roundtrip(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "s.md", persistent=True)
    tools = {t.name: t for t in make_scratch_tools(sc)}
    assert set(tools) == {"read_scratch", "write_scratch"}

    tools["write_scratch"].call(content="my self model: I overshoot by +1")
    assert "overshoot" in tools["read_scratch"].call()

    # Subsequent write replaces the same section (Notes), not appends a new one
    tools["write_scratch"].call(content="updated: I undershoot by -0.5")
    text = tools["read_scratch"].call()
    assert "undershoot" in text
    assert "overshoot" not in text


def test_scratch_persists_across_two_makes(tmp_path: Path):
    """Critical: scratch is per-agent persistent across timesteps. A new tool factory
    pointed at the same MemoryPort must see prior writes."""
    sc = MarkdownMemory(tmp_path / "s.md", persistent=True)
    t1 = {t.name: t for t in make_scratch_tools(sc)}
    t1["write_scratch"].call(content="memory from t=0")

    t2 = {t.name: t for t in make_scratch_tools(sc)}
    assert "memory from t=0" in t2["read_scratch"].call()
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_scratch.py -v`

- [ ] **Step 3: Implement `worker/scratch.py`**

```python
"""Per-agent scratch tools — the agent's private long-term memory.

Symmetric to `worker.tools.workboard.make_workboard_tools`, but bound to a per-
agent MemoryPort instead of the shared workboard. Workers gain `read_scratch` /
`write_scratch` tools when constructed with `agent_memory` (Task 4 wires this).
Writes use `edit` so the scratch holds one canonical 'Notes' section that the
agent rewrites in place — appending would let the scratch grow unbounded.
"""
from memory.base import MemoryPort
from worker.tool import Tool


_SCRATCH_SECTION = "Notes"


def make_scratch_tools(scratch: MemoryPort) -> list[Tool]:
    def _read_scratch() -> str:
        return scratch.read()

    def _write_scratch(content: str) -> str:
        scratch.edit(_SCRATCH_SECTION, content)
        return f"scratch updated ({len(content)} chars)"

    return [
        Tool(
            name="read_scratch",
            description="Read this agent's private long-term notes (persists across timesteps).",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            func=_read_scratch,
        ),
        Tool(
            name="write_scratch",
            description="Replace this agent's private notes with new content (overwrites prior notes).",
            input_schema={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "New full content of the agent's private notes."},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
            func=_write_scratch,
        ),
    ]
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_scratch.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/scratch.py tests/test_scratch.py
git commit -m "feat(worker): scratch tools (per-agent private memory)"
```

---

## Task 4: `Worker.agent_memory` parameter

**Files:**
- Modify: `worker/worker.py`
- Test: `tests/test_worker_agent_memory.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_worker_agent_memory.py`:

```python
import json
from pathlib import Path

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from worker.react import ReactAgent
from worker.role import DEFAULT_ROLE
from worker.worker import Worker


def _empty_toolset(env):
    return []


def test_worker_with_agent_memory_injects_scratch_tools(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    sc = MarkdownMemory(tmp_path / "sc.md", persistent=True)

    llm = FakeLLM([
        json.dumps({"thought": "save", "action": {"tool": "write_scratch", "args": {"content": "my note"}}}),
        json.dumps({"thought": "verify", "action": {"tool": "read_scratch", "args": {}}}),
        json.dumps({"thought": "done", "final": "ok"}),
    ])
    w = Worker(
        agent=ReactAgent(llm, max_steps=4),
        role=DEFAULT_ROLE,
        tools=_empty_toolset,
        env=LocalEnv(root=tmp_path),
        workboard=wb,
        agent_memory=sc,
    )
    result = w.run("task")
    assert result.final_answer == "ok"
    assert "my note" in sc.read()


def test_worker_without_agent_memory_has_no_scratch_tools(tmp_path: Path):
    """Backward compat: agent_memory=None means no scratch tools (milestone-1 behavior)."""
    wb = MarkdownMemory(tmp_path / "wb.md")
    llm = FakeLLM([
        json.dumps({"thought": "try", "action": {"tool": "write_scratch", "args": {"content": "x"}}}),
        json.dumps({"thought": "fallback", "final": "no scratch"}),
    ])
    w = Worker(
        agent=ReactAgent(llm, max_steps=3),
        role=DEFAULT_ROLE,
        tools=_empty_toolset,
        env=LocalEnv(root=tmp_path),
        workboard=wb,
        # agent_memory omitted — defaults to None
    )
    result = w.run("task")
    assert result.final_answer == "no scratch"
    # write_scratch was unknown
    assert "unknown tool" in result.steps[0]["observation"].lower()
```

- [ ] **Step 2: Run — expect failures**

Run: `uv run pytest tests/test_worker_agent_memory.py -v`
Expected: TypeError (Worker doesn't accept agent_memory).

- [ ] **Step 3: Modify `worker/worker.py`**

Add the import at the top:
```python
from worker.scratch import make_scratch_tools
```

Update `Worker.__init__` to accept the new optional parameter (keep all existing parameters in their existing order):

```python
class Worker:
    def __init__(
        self,
        agent: BaseAgent,
        role: Union[Role, RoleSelector],
        tools: ToolsetFactory,
        env: Environment,
        workboard: MemoryPort,
        agent_memory: MemoryPort | None = None,
    ):
        self.agent = agent
        self.role = role
        self.tools_factory = tools
        self.env = env
        self.workboard = workboard
        self.agent_memory = agent_memory
```

In `Worker.run`, where the existing code builds `all_tools = base_tools + workboard_tools`, extend it to also include scratch tools when `agent_memory` is set:

```python
def run(self, task: str) -> AgentResult:
    provisional_ctx = AgentContext(role_name="?", system_prompt="")
    role = self._resolve_role(task, provisional_ctx)
    ctx = AgentContext(role_name=role.name, system_prompt=role.system_prompt)

    base_tools = list(self.tools_factory(self.env))
    workboard_tools = make_workboard_tools(self.workboard)
    scratch_tools = make_scratch_tools(self.agent_memory) if self.agent_memory is not None else []
    all_tools = base_tools + workboard_tools + scratch_tools
    effective = filter_tools(all_tools, role.allowed_tools)

    return self.agent.run(task, effective, ctx)
```

- [ ] **Step 4: Run new tests + regression on existing Worker tests**

Run: `uv run pytest tests/test_worker.py tests/test_worker_agent_memory.py -v`
Expected: 3 (existing) + 2 (new) = 5 passed.

- [ ] **Step 5: Full suite**

Run: `uv run pytest -q`
Expected: 42 passed (40 from prior + 2 new).

- [ ] **Step 6: Commit**

```bash
git add worker/worker.py tests/test_worker_agent_memory.py
git commit -m "feat(worker): agent_memory parameter auto-injects scratch tools"
```

---

## Task 5: `WorkerFactory` signature change — pass Subtask to factory

**Files:**
- Modify: `orchestrator/orchestrator.py`
- Modify: `tests/test_orchestrator.py` (update existing factories)

- [ ] **Step 1: Read current factory call site**

Run: `grep -n "worker_factory" orchestrator/orchestrator.py`

You should see a line in `_run_subtask` like:
```python
worker = self.worker_factory(role, self.workboard)
```

- [ ] **Step 2: Modify `orchestrator/orchestrator.py`**

Update the `WorkerFactory` type alias near the top of the file:

```python
WorkerFactory = Callable[[Role, MemoryPort, Subtask], Worker]
```

(`Subtask` is already imported at the top — verify with `grep "^from\|^import" orchestrator/orchestrator.py`. If not, add `from orchestrator.orchestrator import Subtask` is impossible since it's the same file — `Subtask` is defined in this file at the top.)

In `_run_subtask`, change the factory call:

```python
async def _run_subtask(self, sub: Subtask, sem: asyncio.Semaphore) -> tuple[int, str]:
    role = self._resolve_role(sub.role_name)
    async with sem:
        worker = self.worker_factory(role, self.workboard, sub)
        result = await asyncio.to_thread(worker.run, sub.description)
    return sub.index, result.final_answer
```

- [ ] **Step 3: Update `tests/test_orchestrator.py`**

Open `tests/test_orchestrator.py`. Both `factory(role, wb)` definitions need a third parameter. Update both `def factory(role, wb):` lines to `def factory(role, wb, sub):` (and don't reference `sub` inside — the parameter is just there to satisfy the new signature).

Concretely:

```python
# In test_orchestrator_end_to_end:
def factory(role, wb, sub):
    script = scripts.pop(0)
    return Worker(...)

# In test_orchestrator_respects_strategy:
def factory(role, wb, sub):
    return Worker(...)
```

- [ ] **Step 4: Run — expect existing 2 tests to pass with new signature**

Run: `uv run pytest tests/test_orchestrator.py -v`
Expected: 2 passed.

- [ ] **Step 5: Run smoke test script's import too** (sanity — its factory has the old 2-arg signature and will break at runtime)

Read `scripts/smoke_test.py`: the `def worker_factory(role, wb):` needs the same 3-arg update. Change to `def worker_factory(role, wb, sub):` (don't reference `sub` since milestone-1 task doesn't need it).

- [ ] **Step 6: Full suite**

Run: `uv run pytest -q`
Expected: 42 passed.

- [ ] **Step 7: Commit**

```bash
git add orchestrator/orchestrator.py tests/test_orchestrator.py scripts/smoke_test.py
git commit -m "refactor(orch): WorkerFactory now receives Subtask (enables agent-id threading)"
```

---

## Task 6: GS game module — `G(x, μ, σ)` + `GameParams`

**Files:**
- Create: `scenarios/__init__.py`
- Create: `scenarios/gaussian_squeeze/__init__.py`
- Create: `scenarios/gaussian_squeeze/game.py`
- Test: `tests/test_gs_game.py`

- [ ] **Step 1: Create empty package init files**

```bash
mkdir -p scenarios/gaussian_squeeze
touch scenarios/__init__.py scenarios/gaussian_squeeze/__init__.py
```

- [ ] **Step 2: Write failing tests**

Create `tests/test_gs_game.py`:

```python
import math

import pytest

from scenarios.gaussian_squeeze.game import G, GameParams, parse_action


def test_G_peaks_near_mu():
    params = GameParams(mu=10.0, sigma=2.0)
    # Reward should be larger near mu than far from mu
    assert G(10, params) > G(5, params)
    assert G(10, params) > G(15, params)


def test_G_zero_at_zero_sum():
    params = GameParams(mu=10.0, sigma=2.0)
    assert G(0, params) == 0.0


def test_G_formula():
    params = GameParams(mu=10.0, sigma=2.0)
    expected = 10 * math.exp(-((10 - 10) ** 2) / (2.0 ** 2))
    assert math.isclose(G(10, params), expected, rel_tol=1e-9)


def test_parse_action_clamps_and_rounds():
    assert parse_action("5") == 5
    assert parse_action("5.7") == 6
    assert parse_action("-2") == 0  # clamped
    assert parse_action("11") == 9  # clamped
    assert parse_action("not a number") is None


def test_parse_action_handles_whitespace_and_quotes():
    assert parse_action(' "4" ') == 4
    assert parse_action(" 3\n") == 3
```

- [ ] **Step 3: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_gs_game.py -v`

- [ ] **Step 4: Implement `scenarios/gaussian_squeeze/game.py`**

```python
"""Gaussian Squeeze game numerics: G(x, mu, sigma) reward, action parsing."""
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GameParams:
    mu: float
    sigma: float
    n_agents: int = 5
    action_min: int = 0
    action_max: int = 9


def G(x: float, params: GameParams) -> float:
    """Gaussian Squeeze reward G(x) = x * exp(-(x - mu)^2 / sigma^2)."""
    return x * math.exp(-((x - params.mu) ** 2) / (params.sigma ** 2))


_ACTION_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_action(text: str, lo: int = 0, hi: int = 9) -> int | None:
    """Best-effort extraction of an integer action from a worker's final_answer.
    Returns None if no number found. Rounds floats to nearest int. Clamps to [lo, hi]."""
    if text is None:
        return None
    s = str(text).strip().strip('"').strip("'")
    m = _ACTION_RE.search(s)
    if not m:
        return None
    val = round(float(m.group(0)))
    return max(lo, min(hi, val))
```

- [ ] **Step 5: Run — expect PASS**

Run: `uv run pytest tests/test_gs_game.py -v`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
git add scenarios/__init__.py scenarios/gaussian_squeeze tests/test_gs_game.py
git commit -m "feat(gs): G(x,mu,sigma) reward, GameParams, parse_action"
```

---

## Task 7: GS Role (`scenarios/gaussian_squeeze/role.py`)

**Files:**
- Create: `scenarios/gaussian_squeeze/role.py`

No test file — pure data; covered indirectly by Task 9 strategy tests + driver.

- [ ] **Step 1: Implement `scenarios/gaussian_squeeze/role.py`**

```python
"""Role for Gaussian Squeeze players."""
from worker.role import Role


GS_PLAYER = Role(
    name="gs_player",
    system_prompt=(
        "You are an autonomous agent playing a coordination game called Gaussian Squeeze.\n"
        "There are several agents (each one of you). Each agent independently picks an integer "
        "action a in {0, 1, ..., 9}. The joint sum is x = sum of everyone's actions. The reward "
        "(shared by everyone) is highest when x is close to a hidden target mu.\n\n"
        "Your task brief contains:\n"
        "  - your agent index\n"
        "  - the orchestrator's allocation tau_i (a real number; round to int when picking your action)\n"
        "  - your historical bias (mean of past a_i - tau_i) — use it to compensate\n"
        "  - the orchestrator's current estimate of mu\n\n"
        "Tools:\n"
        "  - read_scratch / write_scratch: your private notes that persist across timesteps. "
        "Use them to remember your tendencies (e.g., 'I usually overshoot tau by +1').\n"
        "  - read_workboard: see what other agents have committed this timestep (may be partial or empty).\n"
        "  - commit_action(action): record your final action to the workboard.\n\n"
        "Suggested loop:\n"
        "  1. read_scratch to recall your self-model.\n"
        "  2. (optional) read_workboard to see peers.\n"
        "  3. commit_action with your chosen integer.\n"
        "  4. (optional) write_scratch with any updated note.\n"
        "  5. respond final = your action as a plain integer string (e.g., \"5\").\n"
    ),
    allowed_tools=None,  # all tools permitted (toolset + workboard + scratch)
)
```

- [ ] **Step 2: Sanity import**

Run: `uv run python -c "from scenarios.gaussian_squeeze.role import GS_PLAYER; print(GS_PLAYER.name)"`
Expected: `gs_player`

- [ ] **Step 3: Commit**

```bash
git add scenarios/gaussian_squeeze/role.py
git commit -m "feat(gs): GS_PLAYER Role with full game prompt"
```

---

## Task 8: GS toolset (`scenarios/gaussian_squeeze/tools.py`)

**Files:**
- Create: `scenarios/gaussian_squeeze/tools.py`
- Test: `tests/test_gs_tools.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_gs_tools.py`:

```python
from pathlib import Path

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from scenarios.gaussian_squeeze.tools import make_gs_toolset_for_agent


def test_commit_action_writes_workboard(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_gs_toolset_for_agent(env, workboard=wb, agent_id=2)}
    out = tools["commit_action"].call(action=5)
    assert "5" in out
    assert "agent_2" in wb.read()
    assert "5" in wb.read()


def test_commit_action_clamps_out_of_range(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_gs_toolset_for_agent(env, workboard=wb, agent_id=0)}
    out = tools["commit_action"].call(action=15)
    assert "9" in out  # clamped
    assert "warning" in out.lower() or "clamp" in out.lower()
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_gs_tools.py -v`

- [ ] **Step 3: Implement `scenarios/gaussian_squeeze/tools.py`**

```python
"""GS-specific tools. The headline tool is `commit_action`, which writes the
agent's chosen action to the shared workboard (so peers can see it) and returns
a confirmation string. The worker is then expected to issue its `final` answer
as the action integer in plain string form."""
from env.base import Environment
from memory.base import MemoryPort
from worker.tool import Tool


def make_gs_toolset_for_agent(
    env: Environment, workboard: MemoryPort, agent_id: int, lo: int = 0, hi: int = 9
) -> list[Tool]:
    """Returns a list of GS-specific tools bound to a particular agent's identity.

    The agent_id closure is intentional — each Worker is built per-agent in
    Orchestrator's worker_factory, so the binding is well-scoped.
    """
    section = f"agent_{agent_id}"

    def _commit_action(action: int) -> str:
        clamped = max(lo, min(hi, int(action)))
        warning = ""
        if clamped != action:
            warning = f" (warning: clamped from {action} to {clamped})"
        workboard.edit(section, f"action={clamped}")
        return f"committed: agent_{agent_id} action={clamped}{warning}"

    return [
        Tool(
            name="commit_action",
            description=(
                f"Commit your chosen integer action in [{lo}, {hi}] to the shared "
                f"workboard. After calling this, respond with the same integer as your final answer."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "integer",
                        "description": f"Integer action in [{lo}, {hi}].",
                        "minimum": lo,
                        "maximum": hi,
                    }
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            func=_commit_action,
        )
    ]
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_gs_tools.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add scenarios/gaussian_squeeze/tools.py tests/test_gs_tools.py
git commit -m "feat(gs): commit_action tool factory bound to agent_id"
```

---

## Task 9: GS strategy (`scenarios/gaussian_squeeze/strategy.py`)

**Files:**
- Create: `scenarios/gaussian_squeeze/strategy.py`
- Test: `tests/test_gs_strategy.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_gs_strategy.py`:

```python
import json
from pathlib import Path

from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from orchestrator.orchestrator import OrchContext
from scenarios.gaussian_squeeze.game import GameParams
from scenarios.gaussian_squeeze.strategy import GSStrategy, History


def test_strategy_returns_n_subtasks(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM([
        json.dumps({"mu_hat": 25.0, "tau": [5.0, 5.0, 5.0, 5.0, 5.0], "reasoning": "even split"}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=25.0, sigma=5.0, n_agents=5), log_memory=log)
    subs = strat.decompose("timestep 0", OrchContext(task="t"))
    assert len(subs) == 5
    assert subs[0].role_name == "gs_player"
    assert "tau" in subs[0].description.lower() or "τ" in subs[0].description
    # All indices unique 0..4
    assert sorted(s.index for s in subs) == [0, 1, 2, 3, 4]


def test_strategy_clamps_tau_to_action_range(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    # LLM returns out-of-range tau values; strategy must clamp to [0, 9]
    llm = FakeLLM([
        json.dumps({"mu_hat": 50.0, "tau": [-3.0, 5.5, 12.0, 9.0, 0.0], "reasoning": "..."}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=50.0, sigma=5.0, n_agents=5), log_memory=log)
    subs = strat.decompose("t", OrchContext(task="t"))
    # Inspect tau values rendered in descriptions — they should all be in [0, 9]
    import re
    for s in subs:
        m = re.search(r"τ.*?=\s*(-?\d+(\.\d+)?)", s.description)
        assert m is not None, s.description
        val = float(m.group(1))
        assert 0.0 <= val <= 9.0, f"tau out of range: {val} in subtask {s.index}"


def test_strategy_handles_empty_log_with_default_prompt(tmp_path: Path):
    """First timestep — orch_log is empty. Strategy should still work."""
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM([
        json.dumps({"mu_hat": 20.0, "tau": [4.0, 4.0, 4.0], "reasoning": "no history; uniform"}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=20.0, sigma=4.0, n_agents=3), log_memory=log)
    subs = strat.decompose("t=0", OrchContext(task="t=0"))
    assert len(subs) == 3


def test_history_parses_orch_log_entries(tmp_path: Path):
    """History parser should pull (t, x, reward, actions, tau) records from prior orch_log entries."""
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    log.append(
        "GS t=0",
        "x=23 reward=0.85 tau=[5.0, 5.0, 5.0, 5.0, 5.0] actions=[5, 4, 5, 4, 5]",
    )
    log.append(
        "GS t=1",
        "x=27 reward=0.91 tau=[5.5, 5.5, 5.5, 5.5, 5.5] actions=[6, 5, 6, 5, 5]",
    )
    h = History.from_log(log.read(), tail=5)
    assert len(h.records) == 2
    assert h.records[0]["x"] == 23
    assert h.records[1]["actions"] == [6, 5, 6, 5, 5]
    biases = h.bias_per_agent(n=5)
    # agent_0: (5-5.0) + (6-5.5) = 0.5 → mean 0.25
    assert abs(biases[0] - 0.25) < 1e-6
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_gs_strategy.py -v`

- [ ] **Step 3: Implement `scenarios/gaussian_squeeze/strategy.py`**

```python
"""GSStrategy — the upper-level decompose call.

Given the orchestrator's log, it asks the LLM to estimate the hidden mu and
propose a per-agent allocation tau_vec. The LLM does inference; pure-numeric
bookkeeping (per-agent bias means) is computed by code and shown as features.
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any

from memory.base import MemoryPort
from orchestrator.llm import LLM
from orchestrator.orchestrator import OrchContext, Subtask
from scenarios.gaussian_squeeze.game import GameParams


# ── History parsing ──────────────────────────────────────────────────────


_RECORD_RE = re.compile(
    r"x=(?P<x>-?\d+(?:\.\d+)?)\s+"
    r"reward=(?P<reward>-?\d+(?:\.\d+)?)\s+"
    r"tau=(?P<tau>\[[^\]]*\])\s+"
    r"actions=(?P<actions>\[[^\]]*\])"
)


def _parse_int_list(s: str) -> list[int]:
    return [int(round(float(x.strip()))) for x in s.strip("[]").split(",") if x.strip()]


def _parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.strip("[]").split(",") if x.strip()]


@dataclass
class History:
    records: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_log(cls, log_text: str, tail: int = 10) -> "History":
        records = []
        for m in _RECORD_RE.finditer(log_text):
            records.append({
                "x": int(round(float(m["x"]))),
                "reward": float(m["reward"]),
                "tau": _parse_float_list(m["tau"]),
                "actions": _parse_int_list(m["actions"]),
            })
        return cls(records=records[-tail:])

    def bias_per_agent(self, n: int) -> list[float]:
        """Mean of (a_i - tau_i) across history, per agent. 0.0 if no history."""
        if not self.records:
            return [0.0] * n
        sums = [0.0] * n
        counts = [0] * n
        for rec in self.records:
            tau = rec["tau"]
            actions = rec["actions"]
            for i in range(min(n, len(tau), len(actions))):
                sums[i] += actions[i] - tau[i]
                counts[i] += 1
        return [(sums[i] / counts[i]) if counts[i] else 0.0 for i in range(n)]


# ── Prompt + parsing ─────────────────────────────────────────────────────


_DECOMPOSE_PROMPT = """\
You are the strategic planner of a Gaussian Squeeze coordination game.

Game rules:
- N = {n} agents, each picks integer action a_i in [0, 9].
- Joint sum x = sum of a_i. Hidden target mu unknown to you.
- Shared reward G(x) = x * exp(-(x - mu)^2 / sigma^2), peaks at x ≈ mu.
- Goal: keep x close to mu.

Recent history (most recent last; empty if first timestep):
{history_block}

Per-agent bias (mean of a_i - tau_i over history; 0 if no history):
{bias_block}

Your job: estimate mu, then propose a per-agent allocation tau (list of {n} reals,
each in [0, 9]) such that sum(tau) ≈ your estimate of mu, AND each tau_i is offset
by the negative of that agent's historical bias (so a_i = tau_i + bias_i ≈ desired).

Output ONLY one JSON object:
{{"mu_hat": <float>, "tau": [<float>, ...], "reasoning": "<one short sentence>"}}
"""


def _format_history(h: History) -> str:
    if not h.records:
        return "(no prior timesteps)"
    return "\n".join(
        f"  t-{len(h.records)-i}: x={r['x']} reward={r['reward']:.3f} tau={r['tau']} actions={r['actions']}"
        for i, r in enumerate(h.records)
    )


def _format_bias(biases: list[float]) -> str:
    return ", ".join(f"agent_{i}={b:+.2f}" for i, b in enumerate(biases))


def _extract_json_object(text: str) -> dict:
    """Extract first balanced {...} from `text`, respecting string literals."""
    s = text.strip()
    # Strip code fences
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                return json.loads(s[start:i + 1])
    raise ValueError(f"no JSON object in: {text[:200]}")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ── Strategy ──────────────────────────────────────────────────────────────


class GSStrategy:
    """Implements DecomposeStrategy.decompose for Gaussian Squeeze."""

    def __init__(
        self, llm: LLM, params: GameParams, log_memory: MemoryPort, last_k: int = 10
    ):
        self.llm = llm
        self.params = params
        self.log = log_memory
        self.last_k = last_k

    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]:
        history = History.from_log(self.log.read(), tail=self.last_k)
        biases = history.bias_per_agent(self.params.n_agents)
        prompt = _DECOMPOSE_PROMPT.format(
            n=self.params.n_agents,
            history_block=_format_history(history),
            bias_block=_format_bias(biases),
        )
        resp = self.llm.complete([{"role": "user", "content": prompt}])
        parsed = _extract_json_object(resp.content)

        mu_hat = float(parsed.get("mu_hat", self.params.mu))
        tau_raw = parsed.get("tau") or []
        if len(tau_raw) != self.params.n_agents:
            # Fall back to even split if LLM produced wrong-shape vector
            target = mu_hat
            tau_raw = [target / self.params.n_agents] * self.params.n_agents
        tau = [
            _clamp(float(v), self.params.action_min, self.params.action_max)
            for v in tau_raw
        ]
        reasoning = str(parsed.get("reasoning", ""))

        subs: list[Subtask] = []
        for i in range(self.params.n_agents):
            description = (
                f"You are agent {i} of {self.params.n_agents} in the Gaussian Squeeze game.\n"
                f"Orchestrator's estimate of hidden mu: mu_hat = {mu_hat:.2f}\n"
                f"Your allocation this timestep: τ_{i} = {tau[i]:.2f}\n"
                f"Your historical bias mean(a_i - τ_i) = {biases[i]:+.2f}\n"
                f"Strategist note: {reasoning}\n\n"
                f"Pick an integer action in [0, 9] that, after your typical bias, lands near τ_{i}.\n"
                f"Use commit_action(action=<int>), then respond with that integer as your final answer."
            )
            subs.append(Subtask(index=i, description=description, role_name="gs_player"))
        return subs
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_gs_strategy.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add scenarios/gaussian_squeeze/strategy.py tests/test_gs_strategy.py
git commit -m "feat(gs): GSStrategy — LLM estimates mu and allocates tau per agent"
```

---

## Task 10: GS driver (`scenarios/gaussian_squeeze/driver.py`)

**Files:**
- Create: `scenarios/gaussian_squeeze/driver.py`
- Test: `tests/test_gs_driver.py`

- [ ] **Step 1: Write failing tests** (with FakeLLM end-to-end on small N=2, T=2)

Create `tests/test_gs_driver.py`:

```python
import json
from pathlib import Path

from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from scenarios.gaussian_squeeze.driver import run_episode_with_llms
from scenarios.gaussian_squeeze.game import GameParams


def test_driver_two_timesteps_two_agents(tmp_path: Path):
    """End-to-end with FakeLLMs: 2 agents, 2 timesteps. Verify orch_log entries
    and that final actions are recoverable."""
    params = GameParams(mu=10.0, sigma=3.0, n_agents=2)

    # Orchestrator LLM: 2 decompose calls (one per timestep)
    orch_scripts = [
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
    ]
    orch_llm = FakeLLM(orch_scripts)

    # Worker LLMs: each agent each timestep needs a script
    # Each worker does: commit_action → final
    def worker_script(action: int) -> list[str]:
        return [
            json.dumps({"thought": "commit", "action": {"tool": "commit_action", "args": {"action": action}}}),
            json.dumps({"thought": "final", "final": str(action)}),
        ]

    # 2 timesteps × 2 agents = 4 worker LLMs
    worker_scripts = [worker_script(5), worker_script(5), worker_script(5), worker_script(5)]
    worker_llm_factory = iter(worker_scripts)

    rows = run_episode_with_llms(
        params=params,
        T=2,
        workspace=tmp_path,
        orch_llm=orch_llm,
        make_worker_llm=lambda: FakeLLM(next(worker_llm_factory)),
    )
    assert len(rows) == 2
    assert rows[0]["actions"] == [5, 5]
    assert rows[0]["x"] == 10
    assert rows[1]["actions"] == [5, 5]
    # orch_log file exists and has both timesteps
    log = (tmp_path / ".orchestrator-log.md").read_text(encoding="utf-8")
    assert "GS t=0" in log
    assert "GS t=1" in log
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_gs_driver.py -v`

- [ ] **Step 3: Implement `scenarios/gaussian_squeeze/driver.py`**

```python
"""GS episode driver — runs T timesteps of the game.

Two entry points:
  - `run_episode_with_llms(...)` — fully parameterized, used in tests with FakeLLMs.
  - `run_episode(params, T)` — convenience wrapper that uses LiteLLM, used in smoke script.
"""
from pathlib import Path
from typing import Callable

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import LLM, LiteLLM
from orchestrator.orchestrator import Orchestrator, Subtask
from worker.hooks import inject_workboard_on_start
from worker.react import ReactAgent
from worker.worker import Worker

from scenarios.gaussian_squeeze.game import GameParams, G, parse_action
from scenarios.gaussian_squeeze.role import GS_PLAYER
from scenarios.gaussian_squeeze.strategy import GSStrategy
from scenarios.gaussian_squeeze.tools import make_gs_toolset_for_agent


def run_episode_with_llms(
    params: GameParams,
    T: int,
    workspace: Path,
    orch_llm: LLM,
    make_worker_llm: Callable[[], LLM],
    log_filename: str = ".orchestrator-log.md",
    workboard_filename: str = ".workboard.md",
    scratch_prefix: str = ".agent-",
) -> list[dict]:
    """Run T timesteps. Returns a list of {t, actions, x, reward, mu_hat?} dicts."""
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
        log_memory=None,  # we write a custom GS-flavored log entry below
        max_parallel=params.n_agents,
        role_registry={"gs_player": GS_PLAYER},
    )

    rows: list[dict] = []
    for t in range(T):
        aggregated = orch.run(f"timestep {t}")
        actions = _parse_actions_from_aggregated(aggregated, params.n_agents,
                                                 lo=params.action_min, hi=params.action_max)
        x = sum(actions)
        reward = G(x, params)
        # Read τ that strategy sent — we re-read from workboard? Actually we kept
        # them in orch_log only when strategy emits. Simpler: re-derive from history's
        # most recent decompose (not stored explicitly). For now, log the actions
        # and let next-timestep history parser handle bias from prior tau records.
        # We need tau in the log for History.bias_per_agent to work — read it from
        # the LAST orchestrator decomposition by inspecting subtask descriptions
        # is messy. Capture tau cleanly by also reading subtask metadata:
        tau = _extract_tau_from_workboard_or_default(workboard, params.n_agents)
        orch_log.append(
            f"GS t={t}",
            f"x={x} reward={reward:.3f} tau={tau} actions={actions}",
        )
        rows.append({"t": t, "actions": actions, "x": x, "reward": reward, "tau": tau})

    return rows


def _parse_actions_from_aggregated(aggregated: str, n: int, lo: int, hi: int) -> list[int]:
    """Aggregated output is `### subtask 0\\n<final_answer>\\n\\n### subtask 1\\n...`.
    Each per-subtask block's final_answer is the agent's int as a string (per role prompt).
    """
    actions = [0] * n
    # Split by '### subtask <i>'
    import re as _re
    parts = _re.split(r"### subtask (\d+)\n", aggregated)
    # parts is like ['', '0', '<body0>\n\n', '1', '<body1>\n\n', ...]
    for j in range(1, len(parts), 2):
        idx = int(parts[j])
        body = parts[j + 1] if j + 1 < len(parts) else ""
        a = parse_action(body, lo=lo, hi=hi)
        if a is not None and 0 <= idx < n:
            actions[idx] = a
    return actions


def _extract_tau_from_workboard_or_default(workboard: MemoryPort, n: int) -> list[float]:
    """Workboard captures committed actions, not τ. We do not have τ readily here.
    Strategy could write it to orch_log itself to avoid this dance — but to keep
    Orchestrator generic we record τ as just the actions themselves at this layer
    (i.e., bias becomes mean(a - a) = 0 — degenerate). Instead, return a marker
    that History.bias_per_agent treats as "no tau info", which it already does
    when records are absent.

    For milestone-2: we accept that the bias signal needs a richer pipeline.
    Record a placeholder of zeros so the regex still parses prior-timestep entries.
    """
    return [0.0] * n


def run_episode(params: GameParams, T: int, workspace: Path | str = "workspace/gs") -> list[dict]:
    """LiteLLM-backed convenience wrapper."""
    return run_episode_with_llms(
        params=params,
        T=T,
        workspace=Path(workspace),
        orch_llm=LiteLLM(),
        make_worker_llm=lambda: LiteLLM(),
    )
```

Wait — there's an issue with `_extract_tau_from_workboard_or_default`. The plan claims bias works but with all-zero τ records bias collapses to mean(a). That breaks the strategy's bias-correction story. Fix in this same task by having `GSStrategy` itself remember the most recently emitted τ and the driver reads it back:

- [ ] **Step 4: Patch `GSStrategy` to expose `last_tau`** (so the driver can log it)

In `scenarios/gaussian_squeeze/strategy.py`, add an instance attribute `self.last_tau: list[float] = []` in `__init__`, and after computing `tau` in `decompose`, set `self.last_tau = list(tau)` before returning. (No new tests — exercised by driver test below.)

- [ ] **Step 5: Use `strategy.last_tau` in driver**

Replace the `_extract_tau_from_workboard_or_default(...)` call with `tau = list(strategy.last_tau) or [0.0] * params.n_agents`. Also remove the unused `_extract_tau_from_workboard_or_default` helper. Update the driver to keep a reference: change `strategy = GSStrategy(...)` and after the loop body uses `strategy.last_tau`. The strategy is already in scope.

Concretely, in the loop:

```python
aggregated = orch.run(f"timestep {t}")
actions = _parse_actions_from_aggregated(aggregated, params.n_agents,
                                         lo=params.action_min, hi=params.action_max)
x = sum(actions)
reward = G(x, params)
tau = list(strategy.last_tau) if strategy.last_tau else [0.0] * params.n_agents
orch_log.append(
    f"GS t={t}",
    f"x={x} reward={reward:.3f} tau={tau} actions={actions}",
)
rows.append({"t": t, "actions": actions, "x": x, "reward": reward, "tau": tau})
```

- [ ] **Step 6: Run — expect PASS**

Run: `uv run pytest tests/test_gs_driver.py -v`
Expected: 1 passed.

- [ ] **Step 7: Full suite**

Run: `uv run pytest -q`
Expected: 53 passed (42 prior + 5 GS game + 2 GS tools + 4 GS strategy + 1 GS driver = 54; double-check the count after running).

- [ ] **Step 8: Commit**

```bash
git add scenarios/gaussian_squeeze/driver.py scenarios/gaussian_squeeze/strategy.py tests/test_gs_driver.py
git commit -m "feat(gs): episode driver + strategy.last_tau for history bookkeeping"
```

---

## Task 11: Smoke script (`scripts/gs_smoke.py`)

**Files:**
- Create: `scripts/gs_smoke.py`

- [ ] **Step 1: Implement**

```python
"""Manual smoke test for Gaussian Squeeze (milestone 2).

Runs T=3 timesteps with N=3 agents against the real LLM (via .env config).
Prints per-timestep results and confirms orch_log was written.

Prerequisites:
  OPENAI_API_KEY (or OPENROUTER_API_KEY) and LLM_MODEL set in .env.
"""
import json
from pathlib import Path

from dotenv import load_dotenv

from scenarios.gaussian_squeeze.driver import run_episode
from scenarios.gaussian_squeeze.game import GameParams


def main() -> None:
    load_dotenv()
    params = GameParams(mu=15.0, sigma=4.0, n_agents=3)
    workspace = Path("workspace/gs").resolve()
    rows = run_episode(params=params, T=3, workspace=workspace)
    print("=" * 60)
    for r in rows:
        print(f"t={r['t']}  actions={r['actions']}  x={r['x']}  reward={r['reward']:.3f}  τ={r['tau']}")
    print("=" * 60)
    print(f"orch_log:  {workspace / '.orchestrator-log.md'}")
    print(f"scratches: {sorted(workspace.glob('.agent-*.md'))}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Sanity import (no API call)**

Run: `uv run python -c "from scripts import gs_smoke; print(gs_smoke.main.__name__)"`
Expected: `main`

- [ ] **Step 3: Commit**

```bash
git add scripts/gs_smoke.py
git commit -m "feat(gs): manual smoke script (N=3, T=3)"
```

- [ ] **Step 4: (Optional) actually run it** — only if the user has API credits.

Run: `uv run python scripts/gs_smoke.py`
Expected (qualitative):
- 3 lines of timestep output, each with `actions`, `x`, `reward`, `τ`
- `workspace/gs/.orchestrator-log.md` exists with 3 `## GS t=...` sections
- `workspace/gs/.agent-0.md`, `.agent-1.md`, `.agent-2.md` exist (may be empty if agents didn't write_scratch)

---

## Task 12: Full-suite gate

- [ ] **Step 1: Run the whole suite**

Run: `uv run pytest -v`
Expected: all tests pass.

- [ ] **Step 2: If any failure, fix it before proceeding.** No commit if no changes.

---

## Task 13: CLAUDE.md update

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Append a section after the existing "Bilevel simplification (WIP, branch `game`)" block**

Append:

```markdown

### Milestone 2: Gaussian Squeeze coordination scenario

`scenarios/gaussian_squeeze/` exercises the bilevel architecture for real:

- **Upper level**: `GSStrategy` (a `DecomposeStrategy`) reads `orch_log` history, asks the LLM to estimate hidden μ and propose per-agent allocation τ.
- **Lower level**: each Worker_i sees `τ_i` + its own `agent_scratch[i]`, optionally peeks at the `workboard`, then `commit_action` + emits final integer.
- **Three memory tiers**: `orch_log` (cross-episode strategy), `workboard` (per-timestep coordination), `agent_scratch[i]` (per-agent self-model, persistent).

New worker-stack additions used here:
- `Worker(agent_memory=...)` auto-injects `read_scratch` / `write_scratch` tools.
- `ReactAgent(pre_step_hook=..., post_step_hook=...)` lets users splice arbitrary read/write algorithms around each LLM call. Three reference hooks live in `worker/hooks.py`.
- `WorkerFactory` signature is `(role, workboard, subtask) -> Worker` — `subtask.index` lets the factory pick the right scratch.

Manual smoke: `uv run python scripts/gs_smoke.py` (N=3, T=3, requires LLM API access).

Spec + plan:
- `docs/superpowers/specs/2026-04-15-bilevel-coordination-gaussian-squeeze-design.md`
- `docs/superpowers/plans/2026-04-15-bilevel-coordination-gaussian-squeeze.md`
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note milestone-2 GS coordination scenario in CLAUDE.md"
```

---

## Final Acceptance

1. `uv run pytest -v` — all tests green.
2. `uv run python scripts/gs_smoke.py` (manual, with API key) — produces 3 timestep rows with non-zero actions, populates `workspace/gs/.orchestrator-log.md` with 3 `## GS t=...` sections, creates per-agent scratch files.
3. `git log --oneline game ^game_theory` — clean, small commits, one per task (plus a couple of fix commits).
4. **Backward compatibility preserved**: all 31 milestone-1 tests still pass. Smoke test 1 (`scripts/smoke_test.py`) still runs.
5. **No edits** to `Memento-S/`, `eval/`, `orchestrator_skills/`, `orchestrator/mcp_server.py`, `orchestrator/orchestrator_agent.py`, `orchestrator/parallel_blackboard.py`, or `tui_app.py`.

## Out of Scope (explicitly)

- True multi-round in-timestep negotiation (we do one ReAct loop per worker per timestep).
- Beating RL baselines on the GS benchmark — this is an architecture demo.
- Hook composition (chaining multiple pre-hooks / post-hooks). One of each is enough for milestone 2; chaining can be added later as a thin wrapper.
- Heterogeneous agent roles. All N agents share `GS_PLAYER`.
- Persisting the strategy's `mu_hat` across runs explicitly — it's reconstructible from `orch_log` records each timestep.
