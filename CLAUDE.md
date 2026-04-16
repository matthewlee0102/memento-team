# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

**Memento Teams** is a multi-agent orchestration system plus a self-improving eval pipeline. An Orchestrator decomposes a user task into parallel subtasks and dispatches them to Memento-S worker agents over an MCP stdio server. The eval pipeline then learns better decomposition strategies from past runs and writes them back as new skills.

This is a **monorepo of two packages**:
- Root (`memento-teams`, `pyproject.toml`) — orchestrator, TUI, eval pipeline.
- `Memento-S/` (`Memento-S/pyproject.toml`) — the worker agent (skill router + ops executor). Installed separately.

## Common commands

```bash
# Install both packages (must sync Memento-S first)
cd Memento-S && uv sync --python 3.12 && cd ..
uv sync --python 3.12

# Run the TUI (primary entry point)
memento-teams
# or
uv run python -c "from tui_app import MementoTeams; MementoTeams().run()"

# Non-TUI entry
uv run python main.py

# Eval pipeline
./eval/learn.sh                # run → verify → reflect (sequential)
./eval/learn.sh --parallel     # run tasks concurrently
./eval/learn.sh --skip-run     # re-verify + reflect only
uv run python eval/run.py --parallel
uv run python eval/verify.py
uv run python eval/reflect.py
```

There is **no configured linter or test runner** in either `pyproject.toml`. Do not invent `pytest`/`ruff` commands — none are wired up.

## Required environment (`.env` at repo root)

```
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=anthropic/claude-sonnet-4-5
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
SERPAPI_API_KEY=...
```

All config is centralized in `Memento-S/core/config.py`. Notable flags:
- `MAX_WORKERS` (default 10) — parallel worker cap.
- `MEMENTO_WORKBOARD_INJECT` — on by default; splices the shared workboard snapshot into every LLM step (`orchestrator/parallel_blackboard.py`). Set `0`/`false`/`off` to disable.
- `SEMANTIC_ROUTER_ENABLED`, `SEMANTIC_ROUTER_TOP_K`, `SKILL_DYNAMIC_FETCH_ENABLED`.

## Architecture — the non-obvious parts

**Two MCP servers, do not confuse them.**
- `Memento-S/mcp_server.py` — standalone worker server (no workboard param).
- `orchestrator/mcp_server.py` — the one the orchestrator uses; adds `workboard` parameter to `execute_subtasks`, writes it to `workspace/.workboard.md`, and runs a worker pool.

**Workers are not function-calling agents.** Memento-S uses an **ops architecture**:
1. LLM is given an op-type list (from `Memento-S/core/skill_engine/planning.py`).
2. LLM returns JSON like `{"ops":[{"type":"read_file","path":"..."}]}`.
3. `skill_engine/skill_executor.py` dispatches each op to its handler (fs / terminal / web / uv / workboard).
4. Results feed back into the LLM loop until the skill terminates.

So adding a capability usually means editing `skill_executor.py` + the relevant `SKILL.md`, not registering an OpenAI tool.

**Skill routing is three-stage** (`Memento-S/core/router.py`): BM25 prefilter → sentence-transformers (BAAI/bge-m3) embeddings → LLM picks final skill from top-K candidates. If no match, `SKILL_DYNAMIC_FETCH_ENABLED` can fetch or create a skill at runtime via the `skill-creator` skill.

**stdout is sacred in `orchestrator/mcp_server.py`.** The MCP SDK uses `sys.stdout.buffer` (fd 1) for JSON-RPC. A `_StderrProxyStdout` class redirects text writes to stderr while preserving `.buffer` for the SDK. Any `print()` or logging to stdout from this process will deadlock the protocol — route logs to stderr or files only.

**Workboard coordination** (`Memento-S/core/workboard.py`, `orchestrator/parallel_blackboard.py`): workers share state through `workspace/.workboard.md` via `read_workboard` / `edit_workboard` ops. When `MEMENTO_WORKBOARD_INJECT` is on, a `before_llm_step` hook re-reads the file and splices a parsed snapshot into every LLM call, so workers see concurrent updates without explicit polling. Per-session history is kept as `.workboard-<session_id>.md`.

## The self-improving eval loop

`eval/learn.sh` orchestrates three stages that you should understand as a pipeline:
1. `eval/run.py` — executes 200 WideSearch tasks (`eval/widesearch.jsonl`) through the orchestrator, saves outputs to `eval/outputs/` and worker logs.
2. `eval/verify.py` — scores outputs against `eval/gold/` CSVs (41 tasks have gold), produces a verify report.
3. `eval/reflect.py` — clusters tasks by decomposition pattern and **writes new skills into `orchestrator_skills/`** (e.g. `decompose-split-by-entity/`, `decompose-split-by-time-period/`, plus updates to `task-router/SKILL.md`).

`orchestrator_skills/` is therefore **generated output**, not hand-authored code. `task-router/SKILL.md` is loaded by the orchestrator at the start of every task to pick a decomposition strategy, so edits to router logic usually belong in `reflect.py` (the generator), not in the generated skill files.

## Key files

| Path | Role |
|---|---|
| `tui_app.py` | Textual TUI; reads `logs/worker-*.jsonl` + live workboard |
| `orchestrator/orchestrator_agent.py` | LangChain orchestrator; loads orchestrator skills, calls `execute_subtasks` |
| `orchestrator/mcp_server.py` | FastMCP server, worker pool, stdout protection |
| `orchestrator/parallel_blackboard.py` | `before_llm_step` workboard-inject hook |
| `Memento-S/core/agent/memento_s_agent.py` | Worker agent entrypoint |
| `Memento-S/core/skill_engine/` | Planning, execution, bridge ops, dynamic skill fetch |
| `Memento-S/core/router.py` | BM25 + embedding + LLM skill routing |
| `Memento-S/core/config.py` | All env vars and op-type sets |
| `orchestrator_skills/` | **Auto-generated** decomposition strategies — do not hand-edit as code |
| `Memento-S/skills/` | Hand-authored worker skills (`SKILL.md` + optional scripts) |

## Bilevel simplification (WIP, branch `game`)

A cleaner re-implementation lives alongside Memento-S:

- `worker/` — `ReactAgent` + `Worker` + `Role` + toolsets (`MINIMAL` / `MEDIUM` / `FULL`). No skill system.
- `env/`    — `Environment` Protocol + `LocalEnv` stub. Real scenario envs to be provided by the user.
- `memory/` — markdown-backed `MemoryPort`; used for workboard, orch_log, orch_scratch.
- `orchestrator/orchestrator.py` — minimal parallel dispatcher with optional `DecomposeStrategy` (skill-like plug-in, default `None`).
- `orchestrator/llm.py` — `LiteLLM` (OpenRouter) + `FakeLLM` for tests.

Milestone-1 smoke test: `uv run python scripts/smoke_test.py` (requires `OPENROUTER_API_KEY`). Unit tests: `uv run pytest`. The legacy Memento-S worker, `eval/`, `mcp_server.py`, TUI, and `orchestrator_skills/` are untouched in this milestone.

Spec + plan:
- `docs/superpowers/specs/2026-04-14-bilevel-simplification-design.md`
- `docs/superpowers/plans/2026-04-14-bilevel-simplification.md`

### Milestone 2: Gaussian Squeeze coordination scenario

`scenarios/gaussian_squeeze/` exercises the bilevel architecture for real:

- **Upper level**: `GSStrategy` (a `DecomposeStrategy`) reads `orch_log` history, asks the LLM to estimate hidden μ and propose per-agent allocation τ.
- **Lower level**: each Worker_i sees `τ_i` + its own `agent_scratch[i]`, optionally peeks at the `workboard`, then `commit_action` + emits final integer.
- **Three memory tiers**: `orch_log` (cross-episode strategy), `workboard` (per-timestep coordination), `agent_scratch[i]` (per-agent self-model, persistent).

New worker-stack additions used here:
- `Worker(agent_memory=...)` auto-injects `read_scratch` / `write_scratch` tools.
- `ReactAgent(pre_step_hook=..., post_step_hook=...)` lets users splice arbitrary read/write algorithms around each LLM call (with safe-fail wrappers). Three reference hooks live in `worker/hooks.py` (on_start, every_step, record_step_to_scratch).
- `WorkerFactory` signature is `(role, workboard, subtask) -> Worker` — `subtask.index` lets the factory pick the right scratch.

Manual smoke: `uv run python scripts/gs_smoke.py` (N=3, T=3, requires LLM API access).

Spec + plan:
- `docs/superpowers/specs/2026-04-15-bilevel-coordination-gaussian-squeeze-design.md`
- `docs/superpowers/plans/2026-04-15-bilevel-coordination-gaussian-squeeze.md`

### Milestone 3 infrastructure: multi-round + hook composition

Two backward-compatible extensions land on top of milestones 1 + 2:

- **`ReactAgent(pre_step_hooks=[...], post_step_hooks=[...])`** — lists of hooks run in order; pipeline semantics for pre-hooks (each sees the previous one's modified messages). Singular and plural forms on the same side are mutually exclusive (raises `ValueError`).
- **`Orchestrator.run_rounds(task, n_rounds=K)`** — dispatches workers K times per timestep. The workboard persists across rounds (agents see peers' prior-round commits); strategy LLM is still called once per timestep. `[Round r+1/K]` prefix is added to subtask descriptions only when K > 1. orch_log appends one entry per round. Default `n_rounds=1` = milestone-2 behavior byte-for-byte.
- **GS driver**: `run_episode(..., n_rounds=K)`. `scripts/gs_smoke.py` has a top-of-file `N_ROUNDS` constant (default 1) for experiments.

Spec + plan:
- `docs/superpowers/specs/2026-04-15-multi-round-and-hook-composition-design.md`
- `docs/superpowers/plans/2026-04-15-multi-round-and-hook-composition.md`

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

### Milestone 5: Overcooked V2 integration

`scenarios/overcooked/` integrates JaxMARL's Overcooked V2 — the first environment with genuine multi-agent coordination (shared pots, spatial bottlenecks, task pipelines):

- **Macro actions**: workers output high-level commands (`pickup ingredient_0`, `place_in pot_0`, `deliver`); a `MacroPlanner` (BFS pathfinding) converts to low-level navigation sequences.
- **Event-driven replan**: orchestrator re-assigns roles on delivery completed or agent stuck.
- **Simultaneous planning**: workers plan from the same state snapshot; collision handled by game physics.
- **MockAdapter** (5×5 grid, no JAX dep) for unit tests; **OvercookedAdapter** (wraps jaxmarl) for real runs.
- **State → text renderer**: ~120 tokens global view for orchestrator, ~80 tokens per-agent view for workers.

Manual smoke: `uv run python scripts/oc_smoke.py` (100 steps, 2 agents; requires LLM API).
Real JAX env: `uv sync --group overcooked` first.

Spec: `docs/superpowers/specs/2026-04-16-overcooked-integration-design.md`
Plan: `docs/superpowers/plans/2026-04-16-overcooked-integration.md`
