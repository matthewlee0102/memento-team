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

### Milestone 6: SWE-bench Verified scenario (IN PROGRESS)

`scenarios/swe_bench/` exercises the bilevel algorithm on real GitHub issue-fixing.
N workers share a single cloned repo + workboard; J is a **dense** signal:

```
J = ALPHA * gen_test_pass_rate + (1 - ALPHA) * judge_score      # ALPHA = 0.5
```

> ⚠️ **2026-06-25/26 AUDIT — the homemade eval was BROKEN; use the OFFICIAL harness.**
> A foundation audit found the in-repo `apply_official_tests_and_run` could not even
> resolve the GOLD patch: the shared `.venv` has urllib3 2.6.3, but requests 2.27's
> test suite imports `SNIMissingWarning` (urllib3 <2 only) → ImportError at collection,
> so EVERY `resolved=False` to date was uninterpretable (env breakage, not solution
> quality). Also: `pytest_env()` (described below in old notes) **never existed** in
> code or git history — a fabricated doc claim; `prepare_workspace` still does
> `pip install -e .`; the eval omitted PASS_TO_PASS; only `psf/requests` was loaded.
>
> **Resolution: switch to the official `swebench` harness (pip pkg, Docker).** Verified
> file-backed: `run_evaluation -p gold -i psf__requests-6028` → `resolved_instances: 1`
> (once other Docker containers were stopped to free the 8GB VM on the 16GB M1; conda
> dep-solve under x86 emulation OOMs otherwise). `swebench` 4.1.0 installed.
> Non-Docker alt (unofficial but uses official `MAP_REPO_VERSION_TO_SPECS`): a fresh
> per-task conda env + `pip install .` pulls the correct urllib3 1.26.20 and gold F2P
> passes — proven, not yet packaged. New canonical architecture: bilevel produces a
> patch → `experiments/swe/results/predictions.jsonl` (official format, written by
> `run_pilot.py`) → official `run_evaluation`. See `experiments/swe/SERVER_RUNBOOK.md`
> (the real runs move to an x86 Linux server, `ssh admin@47.95.166.84`).

**Files (all present, content verified):**
- `data.py` — `SWETask`, `load_pilot_tasks(n)`, `prepare_workspace` (clones bare
  mirror + checkout; **still does `pip install -e .`** despite old docs), `git_diff`,
  `reset_repo` (git reset --hard between episodes, keeps untracked gen test),
  `apply_official_tests_and_run` (**BROKEN/deprecated — F2P only, no per-task env,
  no P2P; do not trust; use the official harness instead**).
- `tools.py` — `make_swe_tools(repo_dir, workboard, agent_id)`: `list_files`,
  `read_file`, `search` (grep), `edit_file` (exact-string, must be unique),
  `run_tests`, `submit_reflection` (writes workboard `agent_{id}` section).
  **Known gap:** `run_tests` here uses plain `sys.executable -m pytest`, NOT
  `pytest_env()` — may still hit import-path issues; revisit if workers can't run tests.
- `strategy.py` — `SWEStrategy`: reads `orch_log` + FULL `workboard`, emits N
  `Subtask(role_name="swe_worker")`; falls back to generic assignments on parse fail.
- `role.py` — `SWE_WORKER` role, minimal-information (no recipe hand-holding).
- `driver.py` — `run_episode(_with_llms)`: `prepare_workspace` →
  `generate_tests` ONCE (frozen for episode) → loop `max_rounds`: Phase I decompose,
  Phase II workers run **sequentially** (shared files, avoid edit races), dense J via
  `compute_J` (logged, NOT strict-ascent-gated — dense signal, per RC Finding 1),
  Phase III `orch_log.append`, break if `J >= j_target` (0.95). After loop: unlink
  gen test, `apply_official_tests_and_run` for resolved/f2p.
- `judge.py` — `generate_tests`, `run_generated_tests`, `judge_diff`, `compute_J`,
  `GEN_TEST_FILE = "test_swe_generated.py"`.
- `experiments/swe/run_pilot.py` — pilot runner. `--n` (default 5), `--model`,
  `--n-agents` (2), `--max-rounds` (3), `--task <instance_id>` (run a single task).
  Writes `results/{instance_id}.json` + `pilot_summary.json`.

**Verified status (file-backed only — do NOT report any number not read from a file):**
The pipeline now runs **end-to-end** on `psf__requests-6028` (3 rounds, 2 agents,
~638s). `experiments/swe/results/psf__requests-6028.json` shows workers make real
edits (`edit_file` ×20, `run_tests` ×8) and a 1342B diff is produced. The scaffold
is no longer the bottleneck.

**Three bugs found from real traces and FIXED this session:**
1. *Test generation* — the reasoning model emits a `Thinking Process:` prose preamble
   with the real code in a single (indented) fenced block. `judge.py` now has
   `_extract_code()` (largest fenced block containing `def test`, then `dedent`) +
   `max_tries=3` retries + raw dump to `repo_dir/_gen_test_raw.txt`. Generated tests
   now run under pytest (a test that FAILS on unfixed code is CORRECT — that's the
   regression signal; `test_pass_rate=0` pre-fix is expected, not a bug).
2. *Unreachable code* — `tools.py` `read_file` truncated at 400 lines with no paging,
   so any symbol below line 400 (e.g. `get_auth_from_url` @985) could never be read or
   edited → 0 edits. Now takes `offset`/`limit` and pages through long files.
3. *Too few steps* — `worker_max_steps` 14 → 28 (workers were burning all steps
   exploring before reaching an edit).

**Old-task Python incompatibility (do not run these on Python 3.10):** `psf__requests-1142`
(and other pre-~2.20 tasks) bundle urllib3 using `from collections import MutableMapping`,
removed in 3.10 → `import requests` fails, so NO test (generated or gold) can run.
Use newer tasks (`6028`, `5414` import OK as requests 2.27). Proper fix = per-task
Python envs (SWE-bench standard); not done.

**Canonical algorithm IS implemented (outer episode k-loop).** `driver.py`
`run_episode_with_llms(..., n_episodes=K)` runs the full bilevel loop:
- *Slow timescale (k)*: same task re-attempted K times. Each episode starts with
  `reset_repo` (revert tracked edits, keep the untracked generated test) +
  `workboard.overwrite("")` (m_e ← ∅). `orch_log` (m_o) persists across episodes.
- *Phase I* (once per episode): `SWEStrategy.decompose` reads m_o + FULL m_e.
  JSON parse hardened via `_parse_assignments_json` (raw_decode scan — the old
  greedy `{.*}` regex failed every round and silently fell back to generic, which
  had nullified m_o evolution).
- *Phase II* (fast timescale, round loop): workers act, dense J logged (not gated).
- *Phase III*: `_meta_reflect()` samples a strategic lesson r_o and appends it to
  orch_log, so the NEXT episode's decompose sees it. Skipped on the final episode.
- CLI: `--episodes K` (default 1 = byte-for-byte the old single-episode behavior).

**Verified working (2-episode run, file-backed):** the m_o evolution has a real
causal effect — ep0 produced 0B diff (workers only explored); its reflection
diagnosed "previous attempt produced no diff … didn't implement any fix"; ep1 then
produced a 3222B diff. Strategy parse warnings = 0.

**Remaining open issues (NOT scaffold bugs):**
- *Worker solution quality (the bottleneck)*: workers consistently avoid editing
  source. Run 1 added debug `logging`; the 2-episode run added a reproduction test
  to `tests/`. Neither fixed `requests/` source → `resolved=False`. This is the
  research problem (role prompt / model / rounds), not infra. Next lever: tighten
  `SWE_WORKER` role to force edits in `requests/*.py`.
- *Judge noise*: the same 3222B diff scored 0.10 then 0.00 across rounds.
- *Pilot task list*: `pilot_tasks.json` is 8 self-picked `psf__requests` tasks, NOT
  an official split. SWE-bench Verified = 500 test instances with NO official
  validation subset; use full SWE-bench `dev` (~225) or Lite `dev` for tuning.

**Run the algorithm (2 re-attempts):**
`uv run python -m experiments.swe.run_pilot --task psf__requests-6028 --n 1 --n-agents 2 --max-rounds 3 --episodes 2`

⚠️ **Hard rule established this session:** NEVER fabricate tool outputs or numbers.
After a tool call, STOP and wait for the real result. Every number reported must come
from a specific file/output line. No "interpreted" or remembered numbers.

## Canonical Algorithm — Bilevel Coordinated Reflection with Gated-Ascent Writes

This is the reference algorithm the scenarios implement. **Workers read the FULL
shared workboard (no slot restriction); writes are gated on J-ascent.**

```
ALGORITHM: Bilevel Coordinated Reflection (gated-ascent)
REQUIRE: query q, initial strategy memory m_o^0, global utility U,
         expected-utility oracle J(m_e) := E_{x ~ p_LLM(·|τ, m_e)}[U(x)],
         success threshold δ
ENSURE:  joint output x_final, evolved strategy memory m_o*

initialise: load m_o^0; fix timescales β_k (leader), α_t (followers)

for global episode k = 1, 2, ...:                  # slow-timescale strategy evolution
    # --- Phase I: Strategic Decomposition (Leader) ---
    sample decomposition τ^k = (τ_1,…,τ_N) ~ p_LLM(·| q, m_o^{k-1})

    # --- Phase II: Gated Asynchronous Execution (Followers) ---
    init shared workboard m_e^0 ← ∅;  step t ← 0
    while J(m_e^t) < J*:                            # fast-timescale until expected utility optimal
        identify active worker set I^t via async scheduling
        for each worker i ∈ I^t  ASYNCHRONOUSLY:
            1. READ (FULL-MEMORY): observe the entire shared workboard m_e   # no slot restriction
            2. GENERATE candidate:
                 x_i^{t+1} ~ p_LLM(·| τ_i, m_e)
                 c_i^{t+1} ~ p_LLM(·| x_i^{t+1}, τ_i, m_e)        # propose reflection
            3. GATED WRITE (accept on J-ascent): evaluate J(m_e^t ⊕ c_i^{t+1})
                 if J(m_e^t ⊕ c_i^{t+1}) > J(m_e^t):   # V := J* − J strictly decreases
                     m_e^{t+1} ← m_e^t ⊕ c_i^{t+1}     # commit: monotone ascent toward J*
                 else:
                     m_e^{t+1} ← m_e^t                 # discard: filters hallucinated/harmful writes
        t ← t + 1

    # --- Phase III: Meta-Reflection & Strategy Update ---
    assemble x_final ← {x_i^T};  U^k = U(x_final)
    if U^k > δ:  return (x_final, m_o^{k-1})          # success
    sample meta-reflection r_o^k ~ p_LLM(·| q, τ^k, m_e^∞, m_o^{k-1})
    m_o^k ← M_o(m_o^{k-1}, r_o^k)                     # slow-scale evolution
```

**Mapping to code** (`scenarios/{resource_contest,overcooked}/`):

| Algorithm element | RC code | OC code |
|---|---|---|
| Phase I `τ ~ p_LLM(·\|q, m_o)` | `RCStrategy.decompose` reads `orch_log` (m_o) | `OvercookedStrategy.decompose_with_state` |
| Worker reads FULL m_e | `inject_workboard_on_start(wb)` injects entire workboard | same hook |
| Reflection candidate `c_i` | `submit_reflection(content)` tool | worker edits workboard section |
| `J(m_e)` surrogate | `J_workboard()` = # agents with a cap claim | `−min_steps_to_delivery` (GT V-table) |
| Phase II gated write | `ablation.gate_workboard_writes` rolls back non-ascending reflections | per-turn workboard gate in `driver.py` |
| Phase III `m_o ← M_o(...)` | append parsed record to `orch_log` | `[gated-write OK]` reflection append |

The variant that fully realises this algorithm in RC is **`algorithm_complete`**
(`gate_workboard_writes=True` + `clear_workboard_per_round=False` +
`strategy_reads_workboard=True`). Run it via:
```
uv run python -m experiments.rc.run_ablation --models MiniMax-M2.7 --variants algorithm_complete --concurrency 4
```

**Known limitation (from ablation):** the monotone-J gate assumes a *stationary*
environment. Under non-stationary caps (`drift`), J-ascent protects stale beliefs
from invalidation — it cannot replace an outdated reflection because the count
never increases. See `experiments/rc/ABLATION_FINDINGS.md` Finding 6.

## Experiment logbook (REQUIRED)

**Every experiment run must be recorded.** After running anything under `experiments/oc/` or `experiments/rc/` (or any new scenario), append an entry to `experiments/LOG.md` with:

- **Date** (absolute, e.g. `2026-05-18`)
- **Scenario + config name** (e.g. `oc/cramped_room`, `rc/easy`)
- **Command run** (exact CLI invocation)
- **Result summary** — key numeric outcome vs. baseline (oracle, random, etc.)
- **Artifacts** — paths to `results/*.json` and `figs/*.png`
- **Notes** — what changed since the last run, anything anomalous, hypotheses to follow up

Do not delete or overwrite old `results/*.json` without first logging the prior state. If a run is exploratory and you don't intend to keep it, still log it as `[exploratory]` so the record stays complete.
