# Bilevel Simplification — Design

**Date:** 2026-04-14
**Branch:** `game` (from `game_theory`)
**Status:** Design approved, pending user review before implementation plan.

## Goal

Replace the Memento-S worker (ops architecture + skill engine + dynamic skill catalog) with a hand-written minimal ReAct worker. Keep the orchestrator + parallel dispatch + workboard coordination main line, but re-express it cleanly through four small abstractions so that agents, environments, roles, and memory can be swapped independently.

First milestone is a clean end-to-end smoke test with **no skills loaded, no eval pipeline, minimal toolset**. Eval self-improvement and skill ecosystem are kept behind optional interfaces for later.

## Non-Goals

- No rewrite of the orchestrator's eval pipeline (`eval/`) in this milestone. It is left untouched and not invoked.
- No migration of the existing `orchestrator_skills/` content. The decompose-strategy interface is preserved; the library of generated strategies is not loaded in the first round.
- No real Docker / sandboxed environment in this milestone. Only the `Environment` base protocol ships; concrete implementations (beyond a 20-line `LocalEnv` stub for smoke testing) are provided by the user separately.

## Architecture

Two layers, four abstractions.

```
┌────────────────────────────────────────────────────────┐
│ Orchestrator                                            │
│   - decomposes task → subtasks                          │
│   - dispatches to worker pool (parallel)                │
│   - aggregates results                                  │
│   - decompose_strategy: Optional[DecomposeStrategy]     │
│   - memory: orch_log (persistent) + orch_scratch (opt)  │
└──────────────────────┬─────────────────────────────────┘
                       │ dispatch(subtask, role)
                       ▼
┌────────────────────────────────────────────────────────┐
│ Worker                                                  │
│   agent:  BaseAgent       (default ReactAgent)          │
│   role:   Role | RoleSelector                           │
│   tools:  list[Tool]      (MINIMAL / MEDIUM / FULL)     │
│   env:    Environment                                   │
│   memory: MemoryPort      (= workboard, shared)         │
└────────────────────────────────────────────────────────┘

Four abstractions (Protocol / ABC):
  BaseAgent     run(task, tools, ctx) → AgentResult
  Environment   fs_read / fs_write / run_shell / http_get
  Role          (name, system_prompt, allowed_tools)
  MemoryPort    read / append / edit / clear
```

Design invariants:
- Worker has **no knowledge of "skill"**. That concept is gone from the worker side.
- Orchestrator **preserves a skill-like interface** under the name `DecomposeStrategy`, default `None`.
- Memory and Workboard share the **same `MemoryPort` abstraction**; they differ only in file path and persistence policy.
- Tools call the Environment. Agents only see Tools. Swapping environments requires zero agent-code changes.

## Worker Layer

```python
# worker/base.py
class BaseAgent(Protocol):
    def run(self, task: str, tools: list[Tool], ctx: AgentContext) -> AgentResult: ...

# worker/react.py
class ReactAgent(BaseAgent):
    """Minimal ReAct loop: thought → action → observation until final answer."""
    def __init__(self, llm, max_steps: int = 20): ...

# worker/role.py
@dataclass(frozen=True)
class Role:
    name: str
    system_prompt: str
    allowed_tools: list[str] | None  # None = all tools permitted

class RoleSelector(Protocol):
    def select(self, task: str, ctx: AgentContext) -> Role: ...

# worker/worker.py
class Worker:
    def __init__(
        self,
        agent: BaseAgent,
        role: Role | RoleSelector,
        tools: list[Tool] = MINIMAL,
        env: Environment,
        memory: MemoryPort,  # required — the workboard
    ): ...
    def run(self, task: str) -> Result:
        # 1. Inject read_workboard / edit_workboard into tools (always)
        # 2. If role is static Role, use directly; if RoleSelector, call .select()
        # 3. Filter tools by role.allowed_tools
        # 4. Delegate to agent.run(...)
```

**Toolset packages** (`worker/toolsets.py`):
| Package | Tools |
|---|---|
| `MINIMAL` | `read_file`, `write_file`, `run_shell`, `web_search` |
| `MEDIUM`  | MINIMAL + `edit_file`, `list_dir`, `fetch_url` |
| `FULL`    | MEDIUM + `uv_install`, `create_subagent` (placeholders) |

Workboard tools (`read_workboard` / `edit_workboard`) are **not** part of any toolset. They are framework-injected by `Worker.run()` and always present regardless of the toolset parameter.

Role is delivered through a **union type** (`Role | RoleSelector`) to keep the static path simple today while leaving the dynamic-routing path open tomorrow. Only static `Role` is exercised in milestone 1.

## Environment Layer

```python
# env/base.py
@dataclass
class ShellResult:
    stdout: str
    stderr: str
    exit_code: int

class Environment(Protocol):
    def fs_read(self, path: str) -> str: ...
    def fs_write(self, path: str, content: str) -> None: ...
    def run_shell(self, cmd: str, timeout: int = 30) -> ShellResult: ...
    def http_get(self, url: str, headers: dict | None = None) -> str: ...

# env/local.py
class LocalEnv(Environment):
    """20-line placeholder stub for milestone-1 smoke test.
    To be replaced by user-provided scenario integrations."""
```

Only `base.py` and a minimal `local.py` stub ship in this milestone. `MockEnv`, `DockerEnv`, and any sandboxed scenario implementations are provided by the user.

## Memory Layer

Unified abstraction — markdown-backed, append/edit by section:

```python
# memory/base.py
class MemoryPort(Protocol):
    def read(self) -> str: ...
    def append(self, section: str, content: str) -> None: ...
    def edit(self, section: str, new_content: str) -> None: ...
    def clear(self) -> None: ...

# memory/markdown.py
class MarkdownMemory(MemoryPort):
    def __init__(self, path: Path, persistent: bool = False): ...
```

Three concrete memory instances:

| Name | Path | Scope | Persistence | Default |
|---|---|---|---|---|
| `workboard` | `workspace/.workboard.md` | one task, shared across workers | cleared on task end; archived as `.workboard-<sid>.md` | on |
| `orch_log` | `workspace/.orchestrator-log.md` | **cross-task**, orchestrator-only | persistent, append-only | on (`ORCH_LOG_ENABLED=true`) |
| `orch_scratch` | `workspace/.orchestrator-scratch.md` | one task, orchestrator-only | cleared on task end | off (`ORCH_SCRATCH_ENABLED=false`) |

`orch_log` entry format (appended per task):

```markdown
## Task <iso-timestamp> — "<task summary>"
### Decomposition
- subtask_0: ...
- subtask_1: ...
### Final output
<summary>
### Score
<verify.py result if available, else "n/a">
```

`orch_scratch` is scoped to a single orchestrator run — useful when a ReAct-style orchestrator needs to track its own intermediate reasoning across multiple decompose/re-plan rounds. Gated behind a flag because milestone-1 uses a one-shot decomposer that does not need it.

## Orchestrator Layer

```python
# orchestrator/orchestrator.py
class DecomposeStrategy(Protocol):
    """Optional interface, default None. Preserves the 'skill-like' plug-in
    shape used by eval/reflect.py so the self-learning loop can plug back in."""
    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]: ...

class Orchestrator:
    def __init__(
        self,
        llm,
        decompose_strategy: DecomposeStrategy | None = None,
        worker_factory: Callable[[Role], Worker] = default_worker_factory,
        log_memory: MemoryPort | None = None,       # orch_log
        scratch_memory: MemoryPort | None = None,   # orch_scratch
        max_parallel: int = 10,
    ): ...

    def run(self, task: str) -> str:
        # 1. decompose: use strategy if provided, else default LLM prompt
        # 2. parallel dispatch to worker_factory(role).run(subtask)
        #    (workers share a single workboard MemoryPort)
        # 3. aggregate
        # 4. append to orch_log: task + decomposition + output + score (if any)
```

The default decompose path is a single LLM call with a fixed prompt. The `DecomposeStrategy` interface leaves the door open for `eval/reflect.py` to inject generated strategies later without any change to the orchestrator.

## Milestone 1 — Minimal Closed Loop

Goal: end-to-end smoke test in the cleanest possible configuration.

Configuration:
- `Orchestrator(llm)` — no strategy, no scratch memory, `orch_log` on
- `Worker(agent=ReactAgent, role=DEFAULT_ROLE, tools=MINIMAL, env=LocalEnv())`
- `workboard` active
- eval pipeline not invoked
- `orchestrator_skills/` not loaded

Smoke test task (candidate): *"Count lines of Python files in the current directory and write the per-file counts to `result.md`."* Expected to exercise `run_shell`, `write_file`, and `edit_workboard`.

Acceptance:
- Orchestrator decomposes into ≥1 subtasks
- At least one worker runs a ReAct loop with tool calls
- `workboard` is written to during the run
- `orch_log` gains one entry after the run
- Final aggregated output is returned

## Delete / Preserve / New

**Delete** (after migrating useful logic):
- `Memento-S/core/skill_engine/`
- `Memento-S/core/router.py`
- `Memento-S/core/workboard.py` (logic moves into `memory/`)
- `Memento-S/skills/`
- `Memento-S/cli/`, `Memento-S/tui/` (root `tui_app.py` is canonical)

**Preserve (minor edits only)**:
- `orchestrator/mcp_server.py` — change only the worker-invocation lines
- `orchestrator/parallel_blackboard.py` — adapt as the workboard-inject hook
- `tui_app.py` — may need log-path updates
- `eval/` — untouched in milestone 1
- `orchestrator_skills/` — untouched in milestone 1, not loaded

**New packages**:
- `worker/` — `base.py`, `react.py`, `role.py`, `worker.py`, `toolsets.py`, `tools/`
- `env/` — `base.py`, `local.py` (stub)
- `memory/` — `base.py`, `markdown.py`
- `orchestrator/orchestrator.py` — new simplified orchestrator alongside existing files

## Open Questions (to resolve during planning)

- Exact interface shape for `Tool` — plain callable vs. dataclass with schema?
- Concurrency model for the worker pool — reuse existing `orchestrator/mcp_server.py` threading, or a simpler `asyncio.gather`?
- Logging and tracing format for ReAct steps — reuse existing `logs/worker-*.jsonl` schema so the TUI keeps working?

These are implementation-plan concerns, not design-level. Listed here so they are not forgotten.
