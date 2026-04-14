# Bilevel Simplification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Memento-S skill-engine worker with a minimal hand-written ReAct worker, swap-ready via four small abstractions (BaseAgent / Environment / Role / MemoryPort), and reach a clean end-to-end smoke test with no skills loaded and no eval pipeline invoked.

**Architecture:** Build new packages `memory/`, `env/`, `worker/`, plus a new simplified `orchestrator/orchestrator.py` alongside existing files. Memory and workboard share a markdown-backed `MemoryPort`. Tools call `Environment`; agents only see `Tool`. The default agent is `ReactAgent`; `Role` is passed in (static today, selector-ready for future). Milestone 1 leaves `eval/`, `orchestrator_skills/`, `mcp_server.py`, and `tui_app.py` untouched.

**Tech Stack:** Python 3.12, `uv`, `pytest` (added), `asyncio` for worker pool, `litellm` (already in deps) for LLM calls, markdown files for memory.

**Reference spec:** [`docs/superpowers/specs/2026-04-14-bilevel-simplification-design.md`](../specs/2026-04-14-bilevel-simplification-design.md)

**Design decisions resolved from spec's open questions:**
- `Tool` = frozen dataclass `(name, description, input_schema: dict, func: Callable)`. No Pydantic.
- Concurrency = `asyncio.gather` in `Orchestrator.run`. Existing `mcp_server.py` threading untouched.
- Logging = JSONL per run at `logs/run-<ts>/worker-<n>.jsonl`, one event per line. Not wired to TUI this milestone.

**Test policy:** pytest added as a dev dep. LLM calls are never made in unit tests — use `FakeLLM` that returns scripted responses.

---

## File Structure

```
memory/
  __init__.py
  base.py              # MemoryPort protocol
  markdown.py          # MarkdownMemory (the only concrete impl)

env/
  __init__.py
  base.py              # Environment protocol + ShellResult
  local.py             # LocalEnv stub (~20 lines, to be replaced by user)

worker/
  __init__.py
  base.py              # BaseAgent, AgentContext, AgentResult
  role.py              # Role, RoleSelector, DEFAULT_ROLE
  tool.py              # Tool dataclass
  toolsets.py          # MINIMAL, MEDIUM, FULL
  react.py             # ReactAgent
  worker.py            # Worker (wires agent + role + tools + env + memory)
  tools/
    __init__.py
    fs.py              # read_file, write_file, edit_file, list_dir
    shell.py           # run_shell
    web.py             # web_search, fetch_url
    workboard.py       # read_workboard, edit_workboard (framework-injected)
    placeholders.py    # uv_install, create_subagent (raise NotImplementedError)

orchestrator/
  orchestrator.py      # Orchestrator, Subtask, DecomposeStrategy, OrchContext
  llm.py               # thin litellm wrapper + FakeLLM for tests

scripts/
  smoke_test.py        # milestone-1 end-to-end smoke test

tests/
  test_memory.py
  test_env_local.py
  test_tool.py
  test_tools_fs.py
  test_tools_workboard.py
  test_react.py
  test_worker.py
  test_orchestrator.py
  conftest.py          # FakeLLM fixture, tmp workspace
```

**Tasks 1–21 below.** Each task is self-contained and ends with a commit.

---

## Task 1: Add pytest and package scaffolding

**Files:**
- Modify: `pyproject.toml` (add `[dependency-groups]` with pytest)
- Create: `memory/__init__.py` `env/__init__.py` `worker/__init__.py` `worker/tools/__init__.py` `tests/__init__.py` `scripts/__init__.py`

- [ ] **Step 1: Add pytest dev dep**

Edit `pyproject.toml`, append after the `[tool.uv]` block:

```toml
[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.23",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 2: Sync**

Run: `uv sync --python 3.12`
Expected: pytest installed.

- [ ] **Step 3: Create empty package init files**

Run:
```bash
mkdir -p memory env worker worker/tools tests scripts
touch memory/__init__.py env/__init__.py worker/__init__.py \
      worker/tools/__init__.py tests/__init__.py scripts/__init__.py
```

- [ ] **Step 4: Verify pytest discovers zero tests**

Run: `uv run pytest -q`
Expected: `no tests ran` (exit 5 is fine).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock memory env worker tests scripts
git commit -m "chore: add pytest and new package scaffolding for bilevel rewrite"
```

---

## Task 2: `MemoryPort` protocol + `MarkdownMemory` impl

**Files:**
- Create: `memory/base.py`
- Create: `memory/markdown.py`
- Test: `tests/test_memory.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_memory.py`:

```python
from pathlib import Path
from memory.markdown import MarkdownMemory


def test_append_creates_file(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "m.md")
    mem.append("Notes", "hello")
    text = mem.read()
    assert "## Notes" in text
    assert "hello" in text


def test_append_preserves_order(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "m.md")
    mem.append("A", "one")
    mem.append("B", "two")
    text = mem.read()
    assert text.index("## A") < text.index("## B")


def test_edit_replaces_section(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "m.md")
    mem.append("A", "first")
    mem.edit("A", "replaced")
    text = mem.read()
    assert "replaced" in text
    assert "first" not in text


def test_clear_removes_content(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "m.md")
    mem.append("A", "x")
    mem.clear()
    assert mem.read() == ""


def test_persistent_flag_skips_clear(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "m.md", persistent=True)
    mem.append("A", "x")
    mem.clear()  # no-op when persistent
    assert "x" in mem.read()
```

- [ ] **Step 2: Run tests — expect import failure**

Run: `uv run pytest tests/test_memory.py -v`
Expected: `ModuleNotFoundError: No module named 'memory.markdown'`

- [ ] **Step 3: Write `memory/base.py`**

```python
from typing import Protocol, runtime_checkable


@runtime_checkable
class MemoryPort(Protocol):
    def read(self) -> str: ...
    def append(self, section: str, content: str) -> None: ...
    def edit(self, section: str, new_content: str) -> None: ...
    def clear(self) -> None: ...
```

- [ ] **Step 4: Write `memory/markdown.py`**

```python
import re
import threading
from pathlib import Path


class MarkdownMemory:
    """Markdown-backed MemoryPort. Sections are H2 headers (`## <name>`).
    Thread-safe via a per-instance lock."""

    def __init__(self, path: Path, persistent: bool = False):
        self.path = Path(path)
        self.persistent = persistent
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def read(self) -> str:
        with self._lock:
            return self.path.read_text(encoding="utf-8")

    def append(self, section: str, content: str) -> None:
        block = f"## {section}\n{content.rstrip()}\n\n"
        with self._lock:
            existing = self.path.read_text(encoding="utf-8")
            self.path.write_text(existing + block, encoding="utf-8")

    def edit(self, section: str, new_content: str) -> None:
        pattern = re.compile(
            rf"(^## {re.escape(section)}\n)(.*?)(?=^## |\Z)",
            re.DOTALL | re.MULTILINE,
        )
        with self._lock:
            text = self.path.read_text(encoding="utf-8")
            replacement = f"## {section}\n{new_content.rstrip()}\n\n"
            new_text, n = pattern.subn(replacement, text)
            if n == 0:
                # section absent — append
                new_text = text + replacement
            self.path.write_text(new_text, encoding="utf-8")

    def clear(self) -> None:
        if self.persistent:
            return
        with self._lock:
            self.path.write_text("", encoding="utf-8")
```

- [ ] **Step 5: Run tests — expect PASS**

Run: `uv run pytest tests/test_memory.py -v`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
git add memory tests/test_memory.py
git commit -m "feat(memory): MemoryPort protocol and markdown-backed impl"
```

---

## Task 3: `Environment` protocol + `LocalEnv` stub

**Files:**
- Create: `env/base.py`
- Create: `env/local.py`
- Test: `tests/test_env_local.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_env_local.py`:

```python
from pathlib import Path
from env.local import LocalEnv


def test_fs_roundtrip(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    env.fs_write("a.txt", "hi")
    assert env.fs_read("a.txt") == "hi"


def test_run_shell_exit_code(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    r = env.run_shell("echo ok")
    assert r.exit_code == 0
    assert "ok" in r.stdout


def test_run_shell_captures_stderr(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    r = env.run_shell("python -c 'import sys; sys.stderr.write(\"bad\"); sys.exit(2)'")
    assert r.exit_code == 2
    assert "bad" in r.stderr
```

- [ ] **Step 2: Run tests — expect import failure**

Run: `uv run pytest tests/test_env_local.py -v`
Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Write `env/base.py`**

```python
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ShellResult:
    stdout: str
    stderr: str
    exit_code: int


@runtime_checkable
class Environment(Protocol):
    def fs_read(self, path: str) -> str: ...
    def fs_write(self, path: str, content: str) -> None: ...
    def run_shell(self, cmd: str, timeout: int = 30) -> ShellResult: ...
    def http_get(self, url: str, headers: dict | None = None) -> str: ...
```

- [ ] **Step 4: Write `env/local.py`**

```python
import subprocess
import urllib.request
from pathlib import Path

from env.base import Environment, ShellResult


class LocalEnv:
    """Placeholder LocalEnv for milestone-1 smoke testing.
    To be replaced with user-provided scenario integrations."""

    def __init__(self, root: Path | str = "."):
        self.root = Path(root).resolve()

    def _resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()
        return p

    def fs_read(self, path: str) -> str:
        return self._resolve(path).read_text(encoding="utf-8")

    def fs_write(self, path: str, content: str) -> None:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def run_shell(self, cmd: str, timeout: int = 30) -> ShellResult:
        proc = subprocess.run(
            cmd, shell=True, capture_output=True, text=True,
            cwd=self.root, timeout=timeout,
        )
        return ShellResult(stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode)

    def http_get(self, url: str, headers: dict | None = None) -> str:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
```

- [ ] **Step 5: Run tests — expect PASS**

Run: `uv run pytest tests/test_env_local.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add env tests/test_env_local.py
git commit -m "feat(env): Environment protocol and LocalEnv stub"
```

---

## Task 4: `Tool` dataclass and registry helpers

**Files:**
- Create: `worker/tool.py`
- Test: `tests/test_tool.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tool.py`:

```python
from worker.tool import Tool, filter_tools


def _t(name):
    return Tool(name=name, description=f"{name} tool", input_schema={"type": "object"}, func=lambda **_: None)


def test_tool_fields():
    t = _t("read_file")
    assert t.name == "read_file"
    assert t.input_schema["type"] == "object"


def test_filter_tools_none_allows_all():
    tools = [_t("a"), _t("b")]
    assert [t.name for t in filter_tools(tools, None)] == ["a", "b"]


def test_filter_tools_by_allowed_names():
    tools = [_t("a"), _t("b"), _t("c")]
    assert [t.name for t in filter_tools(tools, ["a", "c"])] == ["a", "c"]


def test_filter_tools_preserves_given_order():
    tools = [_t("a"), _t("b"), _t("c")]
    assert [t.name for t in filter_tools(tools, ["c", "a"])] == ["a", "c"]
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_tool.py -v`

- [ ] **Step 3: Implement `worker/tool.py`**

```python
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict  # JSON schema-ish; agent uses it to format prompts
    func: Callable[..., Any]

    def call(self, **kwargs) -> Any:
        return self.func(**kwargs)


def filter_tools(tools: list[Tool], allowed: list[str] | None) -> list[Tool]:
    """Return tools filtered by `allowed` names, preserving the order of `tools`.
    `None` means no filter (all allowed)."""
    if allowed is None:
        return list(tools)
    allowed_set = set(allowed)
    return [t for t in tools if t.name in allowed_set]
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_tool.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/tool.py tests/test_tool.py
git commit -m "feat(worker): Tool dataclass and filter_tools helper"
```

---

## Task 5: Filesystem and shell tools (bound to Environment)

**Files:**
- Create: `worker/tools/fs.py`
- Create: `worker/tools/shell.py`
- Test: `tests/test_tools_fs.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tools_fs.py`:

```python
from pathlib import Path
from env.local import LocalEnv
from worker.tools.fs import make_fs_tools
from worker.tools.shell import make_shell_tools


def test_read_write_tools(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_fs_tools(env)}
    tools["write_file"].call(path="x.txt", content="hello")
    assert tools["read_file"].call(path="x.txt") == "hello"


def test_run_shell_tool(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    tool = make_shell_tools(env)[0]
    out = tool.call(cmd="echo hi")
    assert "hi" in out["stdout"]
    assert out["exit_code"] == 0
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_tools_fs.py -v`

- [ ] **Step 3: Implement `worker/tools/fs.py`**

```python
from env.base import Environment
from worker.tool import Tool


def make_fs_tools(env: Environment) -> list[Tool]:
    def _read_file(path: str) -> str:
        return env.fs_read(path)

    def _write_file(path: str, content: str) -> str:
        env.fs_write(path, content)
        return f"wrote {len(content)} chars to {path}"

    return [
        Tool(
            name="read_file",
            description="Read a text file relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            func=_read_file,
        ),
        Tool(
            name="write_file",
            description="Overwrite a text file relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            func=_write_file,
        ),
    ]
```

- [ ] **Step 4: Implement `worker/tools/shell.py`**

```python
from env.base import Environment
from worker.tool import Tool


def make_shell_tools(env: Environment) -> list[Tool]:
    def _run_shell(cmd: str, timeout: int = 30) -> dict:
        r = env.run_shell(cmd, timeout=timeout)
        return {"stdout": r.stdout, "stderr": r.stderr, "exit_code": r.exit_code}

    return [
        Tool(
            name="run_shell",
            description="Run a shell command in the workspace root. Returns stdout, stderr, exit_code.",
            input_schema={
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout": {"type": "integer", "default": 30},
                },
                "required": ["cmd"],
            },
            func=_run_shell,
        )
    ]
```

- [ ] **Step 5: Run — expect PASS**

Run: `uv run pytest tests/test_tools_fs.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add worker/tools/fs.py worker/tools/shell.py tests/test_tools_fs.py
git commit -m "feat(worker): fs + shell tools bound to Environment"
```

---

## Task 6: Web tools (env-backed `web_search` + `fetch_url`)

**Files:**
- Create: `worker/tools/web.py`

- [ ] **Step 1: Implement `worker/tools/web.py`**

```python
import json
import os
import urllib.parse

from env.base import Environment
from worker.tool import Tool


def make_web_tools(env: Environment) -> list[Tool]:
    def _fetch_url(url: str) -> str:
        return env.http_get(url)

    def _web_search(query: str, num_results: int = 5) -> list[dict]:
        """SerpAPI-backed search. Requires SERPAPI_API_KEY env var.
        Uses Environment.http_get so that env swaps still intercept network."""
        key = os.getenv("SERPAPI_API_KEY", "")
        if not key:
            return [{"error": "SERPAPI_API_KEY not set"}]
        q = urllib.parse.urlencode({"q": query, "api_key": key, "num": num_results})
        raw = env.http_get(f"https://serpapi.com/search.json?{q}")
        data = json.loads(raw)
        out = []
        for item in (data.get("organic_results") or [])[:num_results]:
            out.append({
                "title": item.get("title"),
                "link": item.get("link"),
                "snippet": item.get("snippet"),
            })
        return out

    return [
        Tool(
            name="fetch_url",
            description="GET a URL and return its body as text.",
            input_schema={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            func=_fetch_url,
        ),
        Tool(
            name="web_search",
            description="Search the web via SerpAPI and return [{title, link, snippet}].",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "num_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            func=_web_search,
        ),
    ]
```

No test this task — network-dependent; exercised via smoke test and `MockEnv` later.

- [ ] **Step 2: Commit**

```bash
git add worker/tools/web.py
git commit -m "feat(worker): web_search + fetch_url tools routed through Environment"
```

---

## Task 7: Workboard tools (framework-injected)

**Files:**
- Create: `worker/tools/workboard.py`
- Test: `tests/test_tools_workboard.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tools_workboard.py`:

```python
from pathlib import Path
from memory.markdown import MarkdownMemory
from worker.tools.workboard import make_workboard_tools


def test_read_and_edit_workboard(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "wb.md")
    tools = {t.name: t for t in make_workboard_tools(mem)}
    tools["edit_workboard"].call(section="Plan", content="step1")
    assert "step1" in tools["read_workboard"].call()
    tools["edit_workboard"].call(section="Plan", content="step1\nstep2")
    text = tools["read_workboard"].call()
    assert "step2" in text
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_tools_workboard.py -v`

- [ ] **Step 3: Implement `worker/tools/workboard.py`**

```python
from memory.base import MemoryPort
from worker.tool import Tool


def make_workboard_tools(workboard: MemoryPort) -> list[Tool]:
    def _read_workboard() -> str:
        return workboard.read()

    def _edit_workboard(section: str, content: str) -> str:
        workboard.edit(section, content)
        return f"edited section '{section}'"

    return [
        Tool(
            name="read_workboard",
            description="Read the full shared workboard markdown.",
            input_schema={"type": "object", "properties": {}},
            func=_read_workboard,
        ),
        Tool(
            name="edit_workboard",
            description="Replace or create an H2 section in the shared workboard.",
            input_schema={
                "type": "object",
                "properties": {
                    "section": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["section", "content"],
            },
            func=_edit_workboard,
        ),
    ]
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_tools_workboard.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/tools/workboard.py tests/test_tools_workboard.py
git commit -m "feat(worker): workboard tools (framework-injected)"
```

---

## Task 8: Toolset packages (MINIMAL / MEDIUM / FULL)

**Files:**
- Create: `worker/tools/placeholders.py`
- Create: `worker/toolsets.py`

- [ ] **Step 1: Write placeholder tools**

Create `worker/tools/placeholders.py`:

```python
from env.base import Environment
from worker.tool import Tool


def make_placeholder_tools(env: Environment) -> list[Tool]:
    def _unimplemented(**kwargs):
        raise NotImplementedError("placeholder tool; not implemented in milestone 1")

    return [
        Tool(
            name="uv_install",
            description="(placeholder) Install a Python package via uv pip.",
            input_schema={"type": "object", "properties": {"package": {"type": "string"}}, "required": ["package"]},
            func=_unimplemented,
        ),
        Tool(
            name="create_subagent",
            description="(placeholder) Spawn a sub-agent for a nested task.",
            input_schema={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
            func=_unimplemented,
        ),
    ]
```

- [ ] **Step 2: Write additional fs tools for MEDIUM**

Append to `worker/tools/fs.py`:

```python
def make_fs_tools_medium(env: Environment) -> list[Tool]:
    """Extras for MEDIUM: edit_file, list_dir."""

    def _edit_file(path: str, old: str, new: str) -> str:
        text = env.fs_read(path)
        if old not in text:
            raise ValueError(f"substring not found in {path}")
        env.fs_write(path, text.replace(old, new, 1))
        return f"edited {path}"

    def _list_dir(path: str = ".") -> list[str]:
        r = env.run_shell(f"ls -1 {path}")
        return r.stdout.splitlines()

    return [
        Tool(
            name="edit_file",
            description="Replace the first occurrence of `old` with `new` in `path`.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["path", "old", "new"],
            },
            func=_edit_file,
        ),
        Tool(
            name="list_dir",
            description="List entries in a directory relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
            func=_list_dir,
        ),
    ]
```

- [ ] **Step 3: Implement `worker/toolsets.py`**

```python
"""Predefined toolset packages. Callers pass a factory to Worker via the
`tools` parameter. Workboard tools are *not* here — they are injected by
Worker.run() regardless of toolset."""
from typing import Callable

from env.base import Environment
from worker.tool import Tool
from worker.tools.fs import make_fs_tools, make_fs_tools_medium
from worker.tools.shell import make_shell_tools
from worker.tools.web import make_web_tools
from worker.tools.placeholders import make_placeholder_tools


ToolsetFactory = Callable[[Environment], list[Tool]]


def MINIMAL(env: Environment) -> list[Tool]:
    return [
        *make_fs_tools(env),
        *make_shell_tools(env),
        *make_web_tools(env),
    ]


def MEDIUM(env: Environment) -> list[Tool]:
    return [
        *MINIMAL(env),
        *make_fs_tools_medium(env),
    ]


def FULL(env: Environment) -> list[Tool]:
    return [
        *MEDIUM(env),
        *make_placeholder_tools(env),
    ]
```

- [ ] **Step 4: Quick smoke via REPL**

Run:
```bash
uv run python -c "from env.local import LocalEnv; from worker.toolsets import MINIMAL, MEDIUM, FULL; e=LocalEnv(); print([t.name for t in MINIMAL(e)]); print([t.name for t in MEDIUM(e)]); print([t.name for t in FULL(e)])"
```
Expected:
```
['read_file', 'write_file', 'run_shell', 'fetch_url', 'web_search']
['read_file', 'write_file', 'run_shell', 'fetch_url', 'web_search', 'edit_file', 'list_dir']
['read_file', 'write_file', 'run_shell', 'fetch_url', 'web_search', 'edit_file', 'list_dir', 'uv_install', 'create_subagent']
```

- [ ] **Step 5: Commit**

```bash
git add worker/tools/placeholders.py worker/tools/fs.py worker/toolsets.py
git commit -m "feat(worker): MINIMAL / MEDIUM / FULL toolset packages"
```

---

## Task 9: Role, RoleSelector, DEFAULT_ROLE

**Files:**
- Create: `worker/role.py`

- [ ] **Step 1: Implement `worker/role.py`**

```python
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Role:
    name: str
    system_prompt: str
    allowed_tools: list[str] | None = None  # None = all tools permitted


@runtime_checkable
class RoleSelector(Protocol):
    def select(self, task: str, ctx: "AgentContext") -> Role: ...  # noqa: F821


DEFAULT_ROLE = Role(
    name="default",
    system_prompt=(
        "You are a careful autonomous worker. You have a set of tools. "
        "Plan in short steps, call one tool at a time, observe the result, "
        "then continue. When the task is complete, respond with a final answer "
        "and stop calling tools."
    ),
    allowed_tools=None,
)
```

- [ ] **Step 2: Commit**

```bash
git add worker/role.py
git commit -m "feat(worker): Role, RoleSelector protocol, DEFAULT_ROLE"
```

---

## Task 10: `BaseAgent`, `AgentContext`, `AgentResult`

**Files:**
- Create: `worker/base.py`

- [ ] **Step 1: Implement `worker/base.py`**

```python
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from worker.tool import Tool


@dataclass
class AgentContext:
    """Runtime context handed to an agent. Extensible without breaking signature."""
    role_name: str
    system_prompt: str
    workspace_hint: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    final_answer: str
    steps: list[dict]        # list of {thought, action, observation}
    stopped_reason: str      # "final" | "max_steps" | "error"


@runtime_checkable
class BaseAgent(Protocol):
    def run(self, task: str, tools: list[Tool], ctx: AgentContext) -> AgentResult: ...
```

- [ ] **Step 2: Commit**

```bash
git add worker/base.py
git commit -m "feat(worker): BaseAgent protocol, AgentContext, AgentResult"
```

---

## Task 11: LLM wrapper + FakeLLM

**Files:**
- Create: `orchestrator/llm.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Implement `orchestrator/llm.py`**

```python
import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    content: str


@runtime_checkable
class LLM(Protocol):
    def complete(self, messages: list[dict]) -> LLMResponse: ...


class LiteLLM:
    """Thin wrapper over litellm chat completions. Model/base_url/api_key
    from env vars (OPENROUTER_*)."""

    def __init__(self, model: str | None = None):
        import litellm  # lazy
        self._litellm = litellm
        self.model = model or os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-5")
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")

    def complete(self, messages: list[dict]) -> LLMResponse:
        resp = self._litellm.completion(
            model=self.model,
            messages=messages,
            api_key=self.api_key,
            api_base=self.base_url,
        )
        content = resp["choices"][0]["message"]["content"]
        return LLMResponse(content=content)


class FakeLLM:
    """Scripted LLM for tests. Each `complete()` call pops the next scripted
    response. Raises if the script is exhausted."""

    def __init__(self, script: list[str]):
        self._script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> LLMResponse:
        self.calls.append(messages)
        if not self._script:
            raise AssertionError("FakeLLM script exhausted")
        return LLMResponse(content=self._script.pop(0))
```

- [ ] **Step 2: Implement `tests/conftest.py`**

```python
import pytest
from pathlib import Path

from orchestrator.llm import FakeLLM
from env.local import LocalEnv


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def env(workspace: Path) -> LocalEnv:
    return LocalEnv(root=workspace)


@pytest.fixture
def fake_llm_factory():
    def _make(script: list[str]) -> FakeLLM:
        return FakeLLM(script)
    return _make
```

- [ ] **Step 3: Commit**

```bash
git add orchestrator/llm.py tests/conftest.py
git commit -m "feat(llm): LiteLLM wrapper and FakeLLM for tests"
```

---

## Task 12: `ReactAgent` — protocol format

Design the prompt/output contract before writing tests.

**Output protocol:** The LLM must return one JSON object per turn:

```json
{"thought": "...", "action": {"tool": "read_file", "args": {"path": "x.txt"}}}
```

or to finish:

```json
{"thought": "...", "final": "the answer"}
```

ReactAgent parses the JSON, calls the tool, feeds the observation back as a user message, loops until `final` or `max_steps`.

**Files:**
- Create: `worker/react.py`
- Test: `tests/test_react.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_react.py`:

```python
import json
from pathlib import Path

from orchestrator.llm import FakeLLM
from worker.base import AgentContext
from worker.react import ReactAgent
from worker.tool import Tool


def _echo_tool():
    return Tool(
        name="echo",
        description="echo back the input",
        input_schema={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
        func=lambda msg: f"got:{msg}",
    )


def test_react_single_tool_then_final():
    llm = FakeLLM([
        json.dumps({"thought": "use echo", "action": {"tool": "echo", "args": {"msg": "hi"}}}),
        json.dumps({"thought": "done", "final": "answer=got:hi"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=5)
    ctx = AgentContext(role_name="t", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "answer=got:hi"
    assert result.stopped_reason == "final"
    assert len(result.steps) == 2  # tool step + final step


def test_react_hits_max_steps():
    loop_msg = json.dumps({"thought": "spin", "action": {"tool": "echo", "args": {"msg": "x"}}})
    llm = FakeLLM([loop_msg, loop_msg, loop_msg])
    agent = ReactAgent(llm=llm, max_steps=2)
    ctx = AgentContext(role_name="t", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.stopped_reason == "max_steps"
    assert len(result.steps) == 2


def test_react_unknown_tool_becomes_observation():
    llm = FakeLLM([
        json.dumps({"thought": "bad", "action": {"tool": "nope", "args": {}}}),
        json.dumps({"thought": "recover", "final": "ok"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=3)
    ctx = AgentContext(role_name="t", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "ok"
    # step 1 recorded an error observation
    assert "unknown tool" in result.steps[0]["observation"].lower()


def test_react_malformed_json_becomes_observation():
    llm = FakeLLM([
        "not json at all",
        json.dumps({"thought": "recover", "final": "done"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=3)
    ctx = AgentContext(role_name="t", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "done"
    assert "json" in result.steps[0]["observation"].lower()
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_react.py -v`

- [ ] **Step 3: Implement `worker/react.py`**

```python
import json
from typing import Any

from orchestrator.llm import LLM
from worker.base import AgentContext, AgentResult
from worker.tool import Tool


_SYSTEM_TEMPLATE = """\
{role_prompt}

You have these tools:
{tool_list}

Each turn output EXACTLY ONE JSON object, no prose outside it.

To call a tool:
{{"thought": "short reasoning", "action": {{"tool": "<name>", "args": {{...}}}}}}

To finish:
{{"thought": "short reasoning", "final": "your answer"}}

Rules:
- Only one tool call per turn.
- Arguments must match the tool's input_schema.
- When you have enough information, respond with "final".
"""


def _format_tool_list(tools: list[Tool]) -> str:
    lines = []
    for t in tools:
        schema = json.dumps(t.input_schema, ensure_ascii=False)
        lines.append(f"- {t.name}: {t.description}\n  schema: {schema}")
    return "\n".join(lines)


def _safe_json_loads(text: str) -> tuple[Any, str | None]:
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"


class ReactAgent:
    def __init__(self, llm: LLM, max_steps: int = 20):
        self.llm = llm
        self.max_steps = max_steps

    def run(self, task: str, tools: list[Tool], ctx: AgentContext) -> AgentResult:
        tool_map = {t.name: t for t in tools}
        system = _SYSTEM_TEMPLATE.format(
            role_prompt=ctx.system_prompt,
            tool_list=_format_tool_list(tools),
        )
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Task: {task}"},
        ]
        steps: list[dict] = []

        for _ in range(self.max_steps):
            resp = self.llm.complete(messages)
            raw = resp.content.strip()
            parsed, err = _safe_json_loads(raw)

            if err is not None:
                observation = f"error: could not parse JSON ({err}). Re-emit valid JSON."
                steps.append({"thought": None, "action": None, "observation": observation, "raw": raw})
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": observation})
                continue

            thought = parsed.get("thought")

            if "final" in parsed:
                steps.append({"thought": thought, "action": None, "observation": None, "final": parsed["final"]})
                return AgentResult(final_answer=str(parsed["final"]), steps=steps, stopped_reason="final")

            action = parsed.get("action") or {}
            tool_name = action.get("tool")
            args = action.get("args") or {}

            if tool_name not in tool_map:
                observation = f"error: unknown tool '{tool_name}'. Available: {list(tool_map)}"
            else:
                try:
                    result = tool_map[tool_name].call(**args)
                    observation = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as e:
                    observation = f"error: tool '{tool_name}' raised {type(e).__name__}: {e}"

            steps.append({"thought": thought, "action": action, "observation": observation})
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return AgentResult(
            final_answer="",
            steps=steps,
            stopped_reason="max_steps",
        )
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_react.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/react.py tests/test_react.py
git commit -m "feat(worker): minimal ReactAgent with JSON-action protocol"
```

---

## Task 13: `Worker` class — wires agent + role + tools + env + workboard

**Files:**
- Create: `worker/worker.py`
- Test: `tests/test_worker.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_worker.py`:

```python
import json
from pathlib import Path

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from worker.react import ReactAgent
from worker.role import Role, DEFAULT_ROLE
from worker.tool import Tool
from worker.worker import Worker


def _noop_toolset(env):
    return []


def test_worker_injects_workboard_tools(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    llm = FakeLLM([
        json.dumps({"thought": "write wb", "action": {"tool": "edit_workboard", "args": {"section": "P", "content": "hello"}}}),
        json.dumps({"thought": "done", "final": "ok"}),
    ])
    w = Worker(
        agent=ReactAgent(llm, max_steps=4),
        role=DEFAULT_ROLE,
        tools=_noop_toolset,
        env=LocalEnv(root=tmp_path),
        workboard=wb,
    )
    result = w.run("task")
    assert result.final_answer == "ok"
    assert "hello" in wb.read()


def test_worker_role_filters_tools(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    # Allow only read_workboard — edit_workboard must be unavailable
    role = Role(name="reader", system_prompt="read only", allowed_tools=["read_workboard"])
    llm = FakeLLM([
        json.dumps({"thought": "try edit", "action": {"tool": "edit_workboard", "args": {"section": "x", "content": "y"}}}),
        json.dumps({"thought": "fallback", "final": "blocked"}),
    ])
    w = Worker(
        agent=ReactAgent(llm, max_steps=3),
        role=role,
        tools=_noop_toolset,
        env=LocalEnv(root=tmp_path),
        workboard=wb,
    )
    result = w.run("task")
    assert result.final_answer == "blocked"
    # edit_workboard was filtered → observation says "unknown tool"
    assert "unknown tool" in result.steps[0]["observation"].lower()


def test_worker_role_selector(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    picked = Role(name="picked", system_prompt="picked", allowed_tools=None)

    class Sel:
        def select(self, task, ctx):
            return picked

    llm = FakeLLM([json.dumps({"thought": "t", "final": "done"})])
    w = Worker(
        agent=ReactAgent(llm, max_steps=2),
        role=Sel(),
        tools=_noop_toolset,
        env=LocalEnv(root=tmp_path),
        workboard=wb,
    )
    result = w.run("task")
    assert result.final_answer == "done"
```

- [ ] **Step 2: Run — expect ModuleNotFoundError**

Run: `uv run pytest tests/test_worker.py -v`

- [ ] **Step 3: Implement `worker/worker.py`**

```python
from typing import Callable, Union

from env.base import Environment
from memory.base import MemoryPort
from worker.base import AgentContext, AgentResult, BaseAgent
from worker.role import Role, RoleSelector
from worker.tool import Tool, filter_tools
from worker.tools.workboard import make_workboard_tools


ToolsetFactory = Callable[[Environment], list[Tool]]


class Worker:
    def __init__(
        self,
        agent: BaseAgent,
        role: Union[Role, RoleSelector],
        tools: ToolsetFactory,
        env: Environment,
        workboard: MemoryPort,
    ):
        self.agent = agent
        self.role = role
        self.tools_factory = tools
        self.env = env
        self.workboard = workboard

    def _resolve_role(self, task: str, ctx: AgentContext) -> Role:
        if isinstance(self.role, Role):
            return self.role
        return self.role.select(task, ctx)

    def run(self, task: str) -> AgentResult:
        # Preliminary ctx (role_name filled in after selector resolves)
        provisional_ctx = AgentContext(role_name="?", system_prompt="")
        role = self._resolve_role(task, provisional_ctx)
        ctx = AgentContext(role_name=role.name, system_prompt=role.system_prompt)

        base_tools = list(self.tools_factory(self.env))
        workboard_tools = make_workboard_tools(self.workboard)
        # Workboard tools are ALWAYS present, regardless of the toolset factory.
        all_tools = base_tools + workboard_tools
        # Role filter applies to every tool — but workboard tools are visible by default
        # unless the role explicitly enumerates allowed_tools AND omits them.
        effective = filter_tools(all_tools, role.allowed_tools)

        return self.agent.run(task, effective, ctx)
```

- [ ] **Step 4: Run — expect PASS**

Run: `uv run pytest tests/test_worker.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add worker/worker.py tests/test_worker.py
git commit -m "feat(worker): Worker class wiring agent/role/tools/env/workboard"
```

---

## Task 14: Subtask, DecomposeStrategy, default decomposer

**Files:**
- Create: `orchestrator/orchestrator.py` (partial — decomposer only)

- [ ] **Step 1: Implement the decomposer half of `orchestrator/orchestrator.py`**

```python
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from orchestrator.llm import LLM


@dataclass
class Subtask:
    index: int
    description: str
    role_name: str | None = None  # filled by strategy or left default


@dataclass
class OrchContext:
    task: str
    extras: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DecomposeStrategy(Protocol):
    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]: ...


_DEFAULT_DECOMPOSE_PROMPT = """\
You are a task decomposer. Given a user task, split it into 1-5 self-contained
subtasks that can be executed in parallel. Each subtask must be independently
completable and state its own goal.

Return ONLY a JSON array like:
[{"description": "..."}, {"description": "..."}]

Task: {task}
"""


def _extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON array in LLM output: {text[:200]}")
    return json.loads(m.group(0))


def default_decompose(llm: LLM, task: str) -> list[Subtask]:
    prompt = _DEFAULT_DECOMPOSE_PROMPT.format(task=task)
    resp = llm.complete([{"role": "user", "content": prompt}])
    items = _extract_json_array(resp.content)
    return [Subtask(index=i, description=item["description"]) for i, item in enumerate(items)]
```

- [ ] **Step 2: Write a quick test for the decomposer**

Create `tests/test_orchestrator_decompose.py`:

```python
import json
from orchestrator.llm import FakeLLM
from orchestrator.orchestrator import default_decompose


def test_default_decompose_parses_json_array():
    llm = FakeLLM([json.dumps([{"description": "A"}, {"description": "B"}])])
    subs = default_decompose(llm, "do the thing")
    assert [s.description for s in subs] == ["A", "B"]
    assert [s.index for s in subs] == [0, 1]


def test_default_decompose_tolerates_surrounding_prose():
    llm = FakeLLM(['Here you go:\n[{"description": "only"}]\nthat is all'])
    subs = default_decompose(llm, "x")
    assert len(subs) == 1
    assert subs[0].description == "only"
```

- [ ] **Step 3: Run — expect PASS**

Run: `uv run pytest tests/test_orchestrator_decompose.py -v`
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
git add orchestrator/orchestrator.py tests/test_orchestrator_decompose.py
git commit -m "feat(orch): Subtask, DecomposeStrategy protocol, default decomposer"
```

---

## Task 15: `Orchestrator.run` — parallel dispatch + aggregation + orch_log

**Files:**
- Modify: `orchestrator/orchestrator.py`
- Test: `tests/test_orchestrator.py`

- [ ] **Step 1: Append Orchestrator class to `orchestrator/orchestrator.py`**

```python
import asyncio
from datetime import datetime, timezone

from memory.base import MemoryPort
from worker.role import DEFAULT_ROLE, Role
from worker.worker import Worker


WorkerFactory = Callable[[Role, MemoryPort], Worker]


class Orchestrator:
    def __init__(
        self,
        llm: LLM,
        worker_factory: WorkerFactory,
        workboard: MemoryPort,
        decompose_strategy: DecomposeStrategy | None = None,
        log_memory: MemoryPort | None = None,
        scratch_memory: MemoryPort | None = None,
        role_registry: dict[str, Role] | None = None,
        max_parallel: int = 10,
    ):
        self.llm = llm
        self.worker_factory = worker_factory
        self.workboard = workboard
        self.decompose_strategy = decompose_strategy
        self.log_memory = log_memory
        self.scratch_memory = scratch_memory
        self.role_registry = role_registry or {"default": DEFAULT_ROLE}
        self.max_parallel = max_parallel

    def _decompose(self, task: str) -> list[Subtask]:
        if self.decompose_strategy is not None:
            return self.decompose_strategy.decompose(task, OrchContext(task=task))
        return default_decompose(self.llm, task)

    def _resolve_role(self, name: str | None) -> Role:
        if name is None:
            return DEFAULT_ROLE
        return self.role_registry.get(name, DEFAULT_ROLE)

    async def _run_subtask(self, sub: Subtask, sem: asyncio.Semaphore) -> tuple[int, str]:
        role = self._resolve_role(sub.role_name)
        worker = self.worker_factory(role, self.workboard)
        async with sem:
            result = await asyncio.to_thread(worker.run, sub.description)
        return sub.index, result.final_answer

    async def _arun(self, task: str) -> str:
        # Start-of-task: reset workboard, clear scratch if any
        self.workboard.clear()
        if self.scratch_memory is not None:
            self.scratch_memory.clear()

        subtasks = self._decompose(task)
        sem = asyncio.Semaphore(self.max_parallel)
        pairs = await asyncio.gather(*[self._run_subtask(s, sem) for s in subtasks])
        pairs.sort(key=lambda p: p[0])
        sections = [f"### subtask {i}\n{ans}" for i, ans in pairs]
        aggregated = "\n\n".join(sections)

        if self.log_memory is not None:
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            summary = task if len(task) <= 80 else task[:77] + "..."
            body = (
                f"### Decomposition\n"
                + "\n".join(f"- subtask_{s.index}: {s.description}" for s in subtasks)
                + f"\n\n### Final output\n{aggregated}\n\n### Score\nn/a\n"
            )
            self.log_memory.append(f"Task {ts} — \"{summary}\"", body)

        return aggregated

    def run(self, task: str) -> str:
        return asyncio.run(self._arun(task))
```

- [ ] **Step 2: Write tests**

Create `tests/test_orchestrator.py`:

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


def test_orchestrator_end_to_end(tmp_path: Path):
    # Orchestrator LLM: one decomposition call returning 2 subtasks
    orch_llm = FakeLLM([json.dumps([{"description": "A"}, {"description": "B"}])])

    # Each worker gets its own LLM script — build a factory that rotates them.
    scripts = [
        [json.dumps({"thought": "t", "final": "answerA"})],
        [json.dumps({"thought": "t", "final": "answerB"})],
    ]
    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)

    def factory(role, wb):
        script = scripts.pop(0)
        return Worker(
            agent=ReactAgent(FakeLLM(script), max_steps=3),
            role=role,
            tools=_empty_toolset,
            env=env,
            workboard=wb,
        )

    orch = Orchestrator(
        llm=orch_llm,
        worker_factory=factory,
        workboard=workboard,
        log_memory=log,
    )
    out = orch.run("do a thing")
    assert "answerA" in out
    assert "answerB" in out
    # order preserved
    assert out.index("answerA") < out.index("answerB")
    # log updated
    assert "Decomposition" in log.read()
    assert "subtask_0: A" in log.read()


def test_orchestrator_respects_strategy(tmp_path: Path):
    from orchestrator.orchestrator import Subtask

    class FixedStrategy:
        def decompose(self, task, ctx):
            return [Subtask(index=0, description="only")]

    scripts = [[json.dumps({"thought": "t", "final": "done"})]]
    env = LocalEnv(root=tmp_path)
    workboard = MarkdownMemory(tmp_path / "wb.md")

    def factory(role, wb):
        return Worker(
            agent=ReactAgent(FakeLLM(scripts.pop(0)), max_steps=2),
            role=role, tools=_empty_toolset, env=env, workboard=wb,
        )

    # orch_llm never called because strategy short-circuits decompose
    orch = Orchestrator(
        llm=FakeLLM([]),
        worker_factory=factory,
        workboard=workboard,
        decompose_strategy=FixedStrategy(),
    )
    out = orch.run("task")
    assert "done" in out
```

- [ ] **Step 3: Run — expect PASS**

Run: `uv run pytest tests/test_orchestrator.py -v`
Expected: 2 passed.

- [ ] **Step 4: Commit**

```bash
git add orchestrator/orchestrator.py tests/test_orchestrator.py
git commit -m "feat(orch): Orchestrator with parallel dispatch + orch_log append"
```

---

## Task 16: Full-suite gate

- [ ] **Step 1: Run the whole suite**

Run: `uv run pytest -v`
Expected: all tests pass (memory + env + tool + tools_fs + tools_workboard + react + worker + orchestrator_decompose + orchestrator).

- [ ] **Step 2: If any failure, fix it before proceeding.** No commit this task if no changes.

---

## Task 17: Milestone-1 smoke test script

**Files:**
- Create: `scripts/smoke_test.py`

- [ ] **Step 1: Implement `scripts/smoke_test.py`**

```python
"""Milestone-1 end-to-end smoke test.

Runs a tiny task through Orchestrator → Worker → ReactAgent → LocalEnv
with the MINIMAL toolset, real LLM (OpenRouter), and an orch_log.

Expected effects:
  * `workspace/.workboard.md` is written during the run
  * `workspace/.orchestrator-log.md` gains one entry after the run
  * `workspace/result.md` is created by the worker
  * Final aggregated output is printed

Prerequisites:
  OPENROUTER_API_KEY must be set in the environment.
"""
from pathlib import Path

from dotenv import load_dotenv

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import LiteLLM
from orchestrator.orchestrator import Orchestrator
from worker.react import ReactAgent
from worker.role import DEFAULT_ROLE
from worker.toolsets import MINIMAL
from worker.worker import Worker


def main() -> None:
    load_dotenv()
    workspace = Path("workspace").resolve()
    workspace.mkdir(exist_ok=True)

    env = LocalEnv(root=workspace)
    workboard = MarkdownMemory(workspace / ".workboard.md")
    orch_log = MarkdownMemory(workspace / ".orchestrator-log.md", persistent=True)
    llm = LiteLLM()

    def worker_factory(role, wb):
        return Worker(
            agent=ReactAgent(llm=LiteLLM(), max_steps=10),
            role=role,
            tools=MINIMAL,
            env=env,
            workboard=wb,
        )

    orch = Orchestrator(
        llm=llm,
        worker_factory=worker_factory,
        workboard=workboard,
        log_memory=orch_log,
        max_parallel=3,
    )

    task = (
        "Count the number of lines in each Python file directly in the current "
        "working directory. Write a markdown table with columns `file` and `lines` "
        "to `result.md`."
    )
    output = orch.run(task)
    print("=" * 60)
    print("FINAL OUTPUT:")
    print(output)
    print("=" * 60)
    print(f"workboard: {workspace / '.workboard.md'}")
    print(f"orch_log:  {workspace / '.orchestrator-log.md'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit (do not run yet — run is manual / requires API key)**

```bash
git add scripts/smoke_test.py
git commit -m "feat(smoke): milestone-1 end-to-end smoke test script"
```

- [ ] **Step 3: Manual smoke test (optional, requires OPENROUTER_API_KEY)**

Run: `uv run python scripts/smoke_test.py`
Expected:
- `workspace/result.md` exists with a markdown table
- `workspace/.workboard.md` non-empty
- `workspace/.orchestrator-log.md` has a `## Task ...` section
- Final aggregated text printed to stdout

---

## Task 18: Wire a minimal README pointer + acceptance notes

**Files:**
- Modify: `CLAUDE.md` (add a short "Bilevel simplification (WIP)" section)

- [ ] **Step 1: Append to `CLAUDE.md`**

Append at the bottom:

```markdown

## Bilevel simplification (WIP, branch `game`)

A cleaner re-implementation lives alongside Memento-S:

- `worker/` — `ReactAgent` + `Worker` + `Role` + toolsets. No skill system.
- `env/`    — `Environment` protocol + `LocalEnv` stub. Real scenario envs come from the user.
- `memory/` — markdown-backed `MemoryPort`; used for workboard, orch_log, orch_scratch.
- `orchestrator/orchestrator.py` — minimal parallel dispatcher with optional `DecomposeStrategy`.

Milestone-1 smoke test: `uv run python scripts/smoke_test.py` (needs `OPENROUTER_API_KEY`). The legacy Memento-S worker, `eval/`, `mcp_server.py`, TUI, and `orchestrator_skills/` are untouched in this milestone.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: note bilevel simplification (branch game) in CLAUDE.md"
```

---

## Final Acceptance

All of the following must hold at the end of this plan:

1. `uv run pytest -v` — all tests pass, zero failures.
2. `uv run python scripts/smoke_test.py` (manual, with API key) — produces `workspace/result.md`, populates workboard, appends one entry to orch_log.
3. `git log --oneline game ^game_theory` — shows a clean sequence of small commits, one per task.
4. No edits made to `eval/`, `orchestrator_skills/`, `Memento-S/`, `orchestrator/mcp_server.py`, `orchestrator/orchestrator_agent.py`, `orchestrator/parallel_blackboard.py`, or `tui_app.py` (the old stack is left for later migration).
5. `worker/`, `env/`, `memory/`, new `orchestrator/orchestrator.py`, and `orchestrator/llm.py` exist as described.

## Out of Scope (explicitly)

- Migrating `mcp_server.py` to use the new `Worker` (next milestone).
- Re-wiring `tui_app.py` to the new log format.
- Implementing `MockEnv` / `DockerEnv` — user delivers these.
- Re-enabling `eval/` against the new stack.
- Loading `orchestrator_skills/` as `DecomposeStrategy` instances (interface is ready; wiring deferred).
