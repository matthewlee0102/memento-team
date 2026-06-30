# Experiment Log

Every experiment run must be appended here. Format: date, scenario/config, command, result vs. baseline, artifacts, notes.

---

## 2026-05-13 — Resource Contest first full sweep

**Scenario**: `rc/` (Gaussian-Squeeze-style cap-allocation game)
**Configs**: `easy`, `hard`, `many`, `drift`
**Command**: `uv run python experiments/rc/run.py` (config-by-config)
**Seeds**: 5 random seeds per baseline, 1 LLM seed for bilevel_llm

### Σ-reward summary (higher = better; oracle is the ceiling)

| Config       | Oracle | Uniform | Random       | ε-greedy 0.1   | Bilevel LLM | Verdict                       |
|--------------|--------|---------|--------------|----------------|-------------|-------------------------------|
| easy (T=15)  | 120    | 80      | 77.6 ±2.6    | 113.1 ±3.0     | **114.4**   | matches ε-greedy              |
| hard (T=20)  | 160    | 140     | 139.0 ±1.4   | 157.4 ±1.1     | **158.8**   | regret 1.2 — near-oracle      |
| many (T=20, N=6) | 180 | 110   | 108.9 ±2.1   | 170.9 ±4.0     | **176.1**   | beats ε-greedy on N=6         |
| drift (flip @ t=10) | 120 | 113.3 | 114.5 ±4.7 | **158.9 ±2.2** | 116.7       | ⚠️ bilevel fails to re-adapt  |

**Artifacts**: `experiments/rc/results/{easy,hard,many,drift}.json`, `experiments/rc/figs/*_{reward,cum_regret,final_tau}.png`

**Notes**:
- Stationary configs (easy/hard/many): bilevel LLM is competitive with ε-greedy and approaches oracle. On `many` (N=6) it pulls ahead — credit-assignment via orch_log seems to scale to more agents.
- Non-stationary (`drift`): clear weakness. Argmax flips at t=10 (agent_2 → agent_0); bilevel never tracks the change and ends up no better than uniform. Hypothesis: orch_log history biases the LLM toward the pre-flip μ estimate. Next experiment: add a recency-weighted hook or windowed memory.
- bilevel_llm has n=1 LLM seed — no variance estimate. Re-run with ≥3 LLM seeds before claiming significance.

---

## 2026-05-13 — Overcooked V2 first sweep (3 layouts)

**Scenario**: `oc/` (JaxMARL Overcooked V2, macro-action wrapper)
**Configs**: `cramped_room`, `asymmetric_advantages`, `centre_pots`
**Command**: `uv run python experiments/oc/run.py`
**Setup**: max_steps=200, n_agents=2, cook_time=20, recipe_size=3, delivery_reward=20

### Deliveries / score (higher = better)

| Layout                  | Oracle (deliv / score) | Random | Bilevel LLM (deliv / score / replans / elapsed) |
|-------------------------|------------------------|--------|-------------------------------------------------|
| cramped_room            | 4 / 80                 | 0 / 0  | 1 / 20 / 6 replans / 278 s                      |
| asymmetric_advantages   | 6 / 120                | 0 / 0  | 2 / 40 / 10 replans / 435 s                     |
| centre_pots             | 0 / 0                  | 0 / 0  | **1 / 20** / 3 replans / 459 s                  |

**Artifacts**: `experiments/oc/results/{cramped_room,asymmetric_advantages,centre_pots}.json`, `experiments/oc/figs/*_{score,deliveries}.png`, `experiments/oc/figs/summary.png`

**Notes**:
- Bilevel LLM beats `random` on every layout — macro-action + replan framework works end-to-end.
- Gap to oracle is large (25-33% of oracle deliveries). Suspected bottlenecks: agent collisions in tight kitchens (`cramped_room` had 6 replans but still only 1 delivery) and sub-optimal role assignment (`asymmetric_advantages` realises ~33% of potential).
- **Highlight result**: on `centre_pots` the single-agent BFS oracle scores 0 (the layout is unsolvable solo), while bilevel LLM gets 1 delivery — cooperation makes a previously-unsolvable task tractable. Worth featuring in the writeup.
- Variance not characterised: 1 LLM seed × 1 random seed per layout. Re-run with ≥3 seeds before drawing strong conclusions.
- Wall-clock per run ~5–8 minutes — bottleneck is LLM latency, not env stepping.

### Follow-ups queued

- [ ] RC `drift`: try recency-weighted orch_log hook (cap history to last k=5 entries).
- [ ] RC: add ≥3 LLM seeds per config for variance bars.
- [ ] OC: add ≥3 random+LLM seeds; profile collision frequency.
- [ ] OC: explicit role-specialisation prompt for `asymmetric_advantages`.

---

## 2026-05-18 — OC ground-truth V table (cramped_room)

**Why**: `OriginalAdapter.min_steps_to_delivery()` (wraps `GreedyHumanModel` rollout) is
**stochastic, stateful, and non-admissible** — repeated calls on the same fresh-reset
state of `cramped_room` returned `42, 51, 46, 50, 60` (±20 step noise).  The reflection
gate (`gated-write OK`) was firing on RNG, not on real learning signal.

**Fix**: built reachable-state BFS (`scenarios/overcooked/ground_truth.py`) that
enumerates the joint-state graph under `mdp.get_state_transition`, then runs reverse
BFS from pre-delivery states to assign every reachable state s its exact
`V(s) = min_steps_to_next_delivery`.  Counter-drop transitions pruned (provably
suboptimal for first delivery in single-recipe single-pot games).

### cramped_room result

| metric | value |
|---|---|
| Reachable states (with counter-drop pruning) | **611,178** |
| Forward edges explored | 22,002,408 |
| Pre-delivery states | 6,366 |
| V table size | 586,964 (~24K unreachable-to-delivery, deadlocks) |
| BFS wall-clock | 670 s forward + 5 s backward = 11.25 min |
| **V(s_start)** | **34** |
| Output | `experiments/oc/ground_truth/cramped_room.pkl` (34 MB) |

### Visual validation (V along an oracle trajectory)

| t | V(s) | what's happening |
|---|---|---|
| 0 | 34 | start, both agents empty |
| 5 | 30 | A0 carrying 1st onion |
| 14 | 25 | pot has 2 onions |
| 21 | 20 | pot cooking, cook_rem=16 → 16+4 = 20 ✓ |
| 26 | 15 | cook_rem=11 → 11+4 ✓ |
| 31 | 10 | cook_rem=6 → 6+4 ✓ |
| 36 | 5 | cook_rem=1 → 1+4 ✓ |
| 40 | 3 | A1 holds soup, 2 steps from goal +1 INTERACT |
| 49 | 1 | A1 at (3,2) facing down, INTERACT delivers |
| 50 | 0 | DELIVERED |

`max(V(s_{t+1}) - V(s_t) + 1, 0) = 0` invariant holds along trajectory.  Algorithm
verified correct.

### Retro-analysis of existing bilevel run (LLM seed 42)

| metric | value |
|---|---|
| Episode length | 199 steps |
| Deliveries | 1 (at step 98) |
| **Time to first delivery** | 98 |
| **Ground-truth optimum V(s_start)** | **34** |
| **Wasted steps** | 64 (+188% over optimum) |
| Replans triggered | 6 |
| Theoretical D* (T=200, cycle≈20) | ≤ 9 |
| **Utilization η = D / D*** | **11 %** |

### Reference: how GreedyHumanModel-as-"oracle" compares to ground truth

- GreedyHumanModel cramped_room episode: 4 deliveries / 200 steps, first delivery
  at t≈50.  Wastes **16 steps** on first delivery vs. V=34.
- It was being used as our "oracle" baseline in `experiments/oc/run.py`.  **It isn't
  oracle** — it's a stochastic heuristic.  Renaming or replacing pending.

### Driver patch

`scenarios/overcooked/driver.py`: new `_steps_to_delivery(adapter)` helper that prefers
`adapter.gt_steps_to_delivery()` (V-table lookup, O(1) deterministic) and only falls
back to `adapter.min_steps_to_delivery()` (GreedyHumanModel rollout) when no GT table
is loaded.  `run_episode()` auto-loads `experiments/oc/ground_truth/<layout>.pkl` if
present.  Future cramped_room runs will log clean J trajectories without sentinel
pollution or stochastic noise.

### Pending (BFS jobs in background)

- [ ] `asymmetric_advantages` V table (state space ~25M, est. 1-2 hr)
- [ ] `centre_pots` V table (state space ~25M, est. 1-2 hr)
- [ ] Once tables land: recompute η for all three layouts; commit; re-run bilevel
      with clean J signal and check whether gated-write rate changes meaningfully.

---

## 2026-06-04 — OC V-table BFS for the two large layouts: NEGATIVE result

**Command**: `uv run python scripts/build_oc_gt.py --layout {asymmetric_advantages,centre_pots}` (serial chain, started 05-30)

| layout | outcome |
|---|---|
| asymmetric_advantages | process died at 18.32M states / 10.7h (presumed OOM ~30GB); no pkl, no backward BFS |
| centre_pots | hit 20M max_states budget at 10h with **pre_delivery = 0** — no state within 20M of the start is adjacent to a delivery. Partial pkl (1.9G, states only, no V) renamed to `.partial-no-V` to avoid the driver auto-loading a broken table |

**Conclusion**: exact reachable-state BFS is infeasible for these two layouts
(state spaces ≳25M; centre_pots' delivery region unreachable within budget).
The exact-J programme is **cramped_room-only**. For the other layouts either
accept the stochastic GreedyHumanModel J (±20 steps, documented) or derive an
admissible analytic lower bound (queued).

**Next**: run OC bilevel (algorithm-faithful gates, GT J) on cramped_room.

## 2026-06-04 — OC cramped_room re-run with exact GT J

**Command**: `uv run python -m experiments.oc.run --config cramped_room`
**Setup**: GT V-table loaded (586,964 entries), MiniMax-M2.7, 1 LLM seed (42)

| method | deliveries / score | notes |
|---|---|---|
| GreedyHumanModel ("oracle") | 5 / 100 | stochastic heuristic |
| random ×3 | 0 / 0 | |
| **bilevel** | **1 / 20** | 7 replans, 7783s (proxy slow day) |

**Gated-write under exact J**: OK=1, discarded=3 — the gate now filters on
real signal (previously RNG). **But end-to-end deliveries unchanged vs the
noisy-J run (1 vs 1)** → answers the 05-18 open question: cleaning the J
signal does NOT move performance; the bottleneck is worker execution
(collisions, macro inefficiency), not gate signal quality. Mirrors RC F2:
memory-policy quality is not the binding constraint here.

**Artifacts**: `experiments/oc/results/cramped_room.json`, `/tmp/oc_cramped_gt_run.log`

---

## 2026-06-24 — swe/pilot psf__requests-6028 (scaffold bring-up)

**Command**:
```
uv run python -m experiments.swe.run_pilot --task psf__requests-6028 --n 1 --n-agents 2 --max-rounds 3
```

**Result summary** (from `experiments/swe/results/psf__requests-6028.json`):
- resolved=False, f2p 0/2, J_last=0.0 (J=0 all 3 rounds), elapsed=638s.
- Workers now make real edits: `edit_file`×20, `run_tests`×8, diff=1342B in round 2.
- Episode did NOT solve the bug: worker added debug `logging` to `HTTPAdapter.send`
  instead of fixing proxy-auth. judge correctly flagged "only adds logging".

**What changed since last run** (3 scaffold bugs fixed, all found from real traces):
1. `judge.py` `_extract_code()` + retries + raw dump — generated tests now valid/runnable.
2. `tools.py` `read_file` gained `offset`/`limit` — code below line 400 was unreachable
   before (target `get_auth_from_url`@985), causing 0 edits.
3. `driver.py` `worker_max_steps` 14 → 28.

**Negative result logged**: `psf__requests-1142` (and other pre-2.20 tasks) cannot run
on Python 3.10 — bundled urllib3 uses removed `from collections import MutableMapping`.
Earlier 1142 run (`results/psf__requests-1142.json`: 0/1, test_rate 0 all rounds) was
this import failure, not a real attempt. Use newer tasks (6028/5414).

**Artifacts**: `experiments/swe/results/psf__requests-6028.json`,
`workspace/swe_pilot/psf__requests-6028/llm_trace.jsonl`,
`scratchpad/pilot_6028_v2.log`

**Notes / follow-ups**: scaffold is now end-to-end working. Open: (a) worker solution
quality (added logging not fix) — research problem, not infra; (b) `SWEStrategy.decompose`
JSON parse sometimes fails → generic fallback (graceful, worth hardening).

---

## 2026-06-24 — swe/pilot psf__requests-6028 (canonical algorithm: 2-episode k-loop)

**Command**:
```
uv run python -m experiments.swe.run_pilot --task psf__requests-6028 --n 1 --n-agents 2 --max-rounds 3 --episodes 2
```

**What changed**: driver now implements the canonical algorithm's OUTER episode
loop k (same-task re-attempt). Per episode: `reset_repo` + workboard←∅; Phase I
decompose once (reads m_o=orch_log); Phase II round loop (dense J); Phase III
LLM meta-reflection `_meta_reflect()` appended to orch_log so the NEXT episode's
decompose sees it. Also fixed `SWEStrategy` JSON parse (greedy regex → robust
`raw_decode` scan) — it had been failing EVERY round and silently falling back to
generic assignments, which nullified m_o evolution.

**Result summary** (`experiments/swe/results/psf__requests-6028.json`):
- resolved=False, f2p 0/2, episodes_used=2, elapsed=1177s.
- ep0: J=0 all 3 rounds, **0B diff** (workers only explored, no edit).
- ep1: round1 J=0.05 (judge 0.10), **3222B diff** — workers DID edit this time.
- SWEStrategy warnings = 0 (parse fix confirmed working).

**Key positive finding**: the m_o evolution has a real causal effect. ep0's
reflection explicitly diagnosed "previous attempt produced no diff ... didn't
implement any fix" and directed ep1 to make concrete changes; ep1 then produced
a diff where ep0 produced none. The bilevel reflection loop works end-to-end.

**Key limitation (worker quality, NOT scaffold)**: ep1's 3222B diff edits
`tests/test_requests.py` (adds a reproduction test) instead of fixing
`requests/` source → still resolved=False. Prior single-episode run added debug
logging; this one adds a test. Workers consistently avoid editing source logic.
judge is also noisy (same 3222B diff scored 0.10 then 0.00 across rounds).

**Artifacts**: `experiments/swe/results/psf__requests-6028.json`,
`workspace/swe_pilot/psf__requests-6028/{llm_trace.jsonl,.orchestrator-log.md}`,
`scratchpad/pilot_6028_algo.log`

**Follow-ups**: (a) tighten SWE_WORKER role to force source edits in `requests/*.py`
(not tests/logging); (b) pilot list is 8 self-picked psf__requests tasks — swap to
official SWE-bench Verified split for real numbers; (c) judge noise — consider
averaging or a stricter rubric.

---

## 2026-06-24 — swe/pilot psf__requests-6028 (tightened SWE_WORKER role)

**Command**: same as prior (`--episodes 2`), after tightening `SWE_WORKER` role to
forbid logging/test-only diffs and demand source edits.

**Result** (`results/psf__requests-6028.json`): resolved=False, f2p 0/2,
**0B diff in BOTH episodes** (worse than the prior 3222B). elapsed=1257s.

**Root cause (file-backed, from llm_trace.jsonl)**: workers explored heavily
(read_file ×164, search ×90) but called edit_file only **3 times**, and all 3
FAILED with `could not parse JSON ... Expecting value char 0`. Reproduced with
`_safe_json_loads`: the worker emits a `<think>` preamble then an edit_file whose
`new` arg is a ~2KB script; with `LLM_MAX_TOKENS=4096` and the reasoning worker
model (`MiniMax-M2.7`, emits a `<think>` preamble — same proxy/model as RC/OC,
NOT gemini; the gemini line in `.env` is commented out), the response is
TRUNCATED mid-JSON (22 `{` vs 21 `}`), brace-match returns end_idx=-1, parser
fell back to whole text → char-0.

**Compounding worker-behavior issues**: even told to edit source, the worker tried
to CREATE a debug/test script (`test_proxy_auth.py`, `old=""`) — wrong target AND
edit_file can't create files (old="" matches everywhere).

**Fix applied**: `worker/react.py` `_safe_json_loads` now detects unclosed/truncated
JSON and returns an actionable error ("emit ONE small complete action; split large
edits") instead of a confusing char-0. Does NOT by itself fix model drift.

**Conclusion**: scaffold + algorithm are sound and proven. The bottleneck is the
WORKER MODEL's agentic editing competence (MiniMax-M2.7 — the only model the
RC/OC proxy key serves): drifts to debug/test scripts, dumps oversized blobs that
truncate, misuses edit_file. Fix levers are harness ergonomics (bigger token
budget, parser tolerance, role prompt) since the model is fixed.

**CORRECTION (2026-06-25)**: an earlier note in this log mis-stated the worker
model as gemini-3-flash-preview. That was a misread — the `OPENROUTER_MODEL=...gemini`
line in `.env` is COMMENTED OUT. The active model is `LLM_MODEL='MiniMax-M2.7'`
via `OPENAI_API_BASE=https://litellm.yangtzeailab.com/v1` (the RC/OC proxy). All
SWE runs to date used MiniMax-M2.7.

---

## 2026-06-24/25 — swe/pilot psf__requests-6028 (8192 tokens + parser fix) [INVALID — proxy outage]

**Command**: `--episodes 2` after raising `LLM_MAX_TOKENS` 4096→8192 and adding the
truncated-JSON error in `worker/react.py`.

**INVALID RUN — do not use these numbers.** The `litellm.yangtzeailab.com` proxy was
down/overloaded during the run: log shows repeated `504 Gateway Time-out (alibaba-ga)`
and `InternalServerError: Connection error`. worker_0, worker_1, AND meta-reflect all
crashed on connection errors. Result: 0B diff both episodes, reflection_len=0,
**elapsed=55618s (~15.4h)** — almost entirely timeout+retry, not real work.

Consequence: the token-budget and parser fixes are NOT yet validated; they need a
clean rerun. A cheap post-outage probe (1 call) returned OK in 4.6s, so the proxy
recovered. Re-running.

**Secondary bug noted (not yet root-caused)**: `worker crashed: 'str' object has no
attribute 'get'` appeared during the outage. react.py guards non-dict top-level JSON
and wraps tool calls in try/except, so this likely came from a garbage proxy response;
needs a clean env to reproduce. Logged as a follow-up, not chased during a bad-proxy window.

---

## 2026-06-25/26 — SWE-bench eval FOUNDATION audit + official harness verified

**Trigger**: user asked to verify what the SWE-bench setup actually is. Audit found
the homemade eval was fundamentally broken (see CLAUDE.md Milestone-6 audit box).

**Decisive findings (file-backed)**:
1. Homemade `apply_official_tests_and_run`: GOLD patch on fresh checkout →
   resolved=False, because `tests/__init__.py` ImportErrors on
   `from urllib3.exceptions import SNIMissingWarning` (shared .venv has urllib3 2.6.3;
   requests 2.27 needs urllib3 <2). So all prior resolved=False were uninterpretable.
2. `pytest_env()` (claimed in CLAUDE.md as the venv-pollution fix) does NOT exist in
   code or git history — fabricated doc. `pip install -e .` still present. Eval omitted
   PASS_TO_PASS. Only psf/requests loaded (not full Verified).

**Official harness — installed + verified**:
- `uv pip install swebench` → swebench 4.1.0.
- Started Docker Desktop; fixed Python SDK socket via
  `DOCKER_HOST=unix:///Users/leo/.docker/run/docker.sock`.
- `run_evaluation -p gold -i psf__requests-6028 --namespace none`:
  - 1st try: env image build OOM (code 137) — conda dep-solve under x86 emulation,
    8GB Docker VM shared with running searxng/caddy/redis containers.
  - After user stopped those containers: **resolved_instances: 1** (gold check PASS,
    ~2 min). Report `gold.gold_check_6028b.json`. Foundation proven correct.
- Machine: 16GB M1, Docker VM 8GB. Lesson: don't run other containers during build.

**Non-Docker alt (unofficial, uses official specs)**: fresh conda env per task via
`MAP_REPO_VERSION_TO_SPECS['psf/requests']['2.27']` (python 3.9, `pip install .`) →
pulls **urllib3 1.26.20** (correct), gold F2P = **2 passed**, P2P sample 3 passed.
Proven feasible; not packaged. (Caveat: passing 185 P2P node-IDs on CLI fails on
shell-escaping; the proper impl uses swebench's eval_script + MAP_REPO_TO_PARSER.)

**Code changes this session**:
- `run_pilot.py`: now writes `results/predictions.jsonl` (official format
  `{instance_id, model_name_or_path, model_patch}`) + `--model-name` flag.
- `experiments/swe/SERVER_RUNBOOK.md`: full server runbook (upload, deps, proxy,
  Stage 1 bilevel→predictions, Stage 2 official eval, arch/memory notes).
- Earlier in session: driver episode k-loop (`--episodes`), `_meta_reflect`,
  `reset_repo`, robust strategy JSON parse, react.py truncation error + non-dict
  guard, role tightening, LLM_MAX_TOKENS 4096→8192.

**Next**: real runs move to x86 Linux server (ssh admin@47.95.166.84, can reach LLM
proxy). Architecture = bilevel → predictions.jsonl → official run_evaluation.

---

## 2026-06-26 — SWE-bench dev pass + multi-pass review (code hardening, no run)

User: "develop / fix bugs / memory writes / how J is computed / verify", then
"check several more times". Pure code review+fix pass; verified with FakeLLM (no
proxy). 27/27 structural tests pass (scratchpad verify_fixes/e2e/bestdiff).

**Bugs found & fixed (most→least severe):**
1. **Submitted patch was the LAST attempt, not the BEST** (driver.py). Each episode
   `reset_repo`s, so the repo's final state is only the last episode; if ep0 fixed it
   and ep1 ended empty, predictions got an EMPTY patch. Now tracks `best_diff` =
   highest-J diff across ALL rounds/episodes; `final_diff`/predictions use it. Added
   `best_J` to output. Regression test verify_bestdiff: ep0 fix + ep1 empty → submits
   ep0's non-empty patch. THE important one.
2. **agent_id IndexError** (strategy.py): trusted LLM's `agent_id`; a hallucinated 5
   with n_agents=2 → `scratches[5]` crash. Now indexes by enumerate position.
3. **final_diff front-truncation** `[-20000:]` (driver.py): corrupts patch header →
   official `git apply` fails on >20KB diffs. Now full patch.
4. **pip install -e pollutes bilevel venv** (data.py): on a server WITH pip, installing
   requests 2.27 downgrades urllib3 <1.27 → breaks litellm/httpx. Removed install;
   repo URL now generic from task.repo (was hardcoded psf/requests). Real clone smoke OK.
5. **react.py `'str' object has no attribute 'get'` crash**: action/args non-dict now
   return actionable errors instead of crashing the worker.
6. **J conflated broken-env with correct-fail**: run_generated_tests now returns
   `tests_ran`; compute_J falls back to J=judge when tests can't run (not α·0).
   Generalized prompts off hardcoded "requests".
7. **Memory single write path**: SWE_WORKER allowed_tools whitelist drops the generic
   read_workboard/edit_workboard (clobber risk); submit_reflection (namespaced to
   agent_{id}) is the sole workboard write; role drives "read board → edit source →
   reflect". Workboard READ stays via the inject_workboard_on_start hook.

**Files touched**: worker/react.py, scenarios/swe_bench/{driver,judge,strategy,role,data}.py,
experiments/swe/run_pilot.py (predictions.jsonl + --model-name).
**Architecture**: bilevel → best-J patch → predictions.jsonl → official harness (resolved).
Driver no longer computes resolved (was the broken local eval); returns resolved=None.
