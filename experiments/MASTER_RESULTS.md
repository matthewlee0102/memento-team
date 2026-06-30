# Memento-Team — Complete Experimental Record

**Self-contained document: method, settings, prompts, all results, trajectory evidence,
analysis, and methodology lessons. Readable without the codebase.**

Last updated 2026-05-30. Models: MiniMax-M2.7 (primary), Kimi-K2.6 (validation).
71 LLM episodes total, 0 unrecovered failures.

---

# PART I — METHOD

## 1. The Canonical Algorithm

**Bilevel Coordinated Reflection with Gated-Ascent Writes.** Two frozen-LLM
levels interact exclusively through external text memories: a slow-timescale
**leader** (orchestrator) and fast-timescale **followers** (workers). No
gradient updates anywhere; all adaptation is text edits.

```
REQUIRE: query q, initial strategy memory m_o^0, global utility U,
         expected-utility oracle J(m_e) := E_{x~p_LLM(·|τ,m_e)}[U(x)], threshold δ

for episode k = 1, 2, ...:                                  # slow timescale
    # Phase I — Strategic Decomposition (Leader)
    τ^k = (τ_1,…,τ_N) ~ p_LLM(·| q, m_o^{k-1})

    # Phase II — Gated Asynchronous Execution (Followers)
    m_e ← ∅
    while J(m_e) < J*:                                       # fast timescale
        for each active worker i ASYNCHRONOUSLY:
            1. READ FULL m_e (no slot restriction)
            2. x_i ~ p_LLM(·|τ_i, m_e);  c_i ~ p_LLM(·|x_i, τ_i, m_e)   # reflection
            3. GATED WRITE: commit c_i iff J(m_e ⊕ c_i) > J(m_e), else discard

    # Phase III — Meta-Reflection & Strategy Update
    U^k = U(x_final);  if U^k > δ: return
    r_o^k ~ p_LLM(·| q, τ^k, m_e^∞, m_o^{k-1});  m_o^k ← M_o(m_o^{k-1}, r_o^k)
```

## 2. System Architecture

Three markdown-file memories, three timescales, file-lock protected:

| Memory | File | Lifetime | Writer | Reader |
|---|---|---|---|---|
| **workboard (m_e)** | `.workboard.md` | per planning window (default: cleared per round) | workers (tool side-effects / `submit_reflection`) | all workers via context injection; strategy iff `algorithm_complete` |
| **scratch_i** | `.agent-<i>.md` | persistent across rounds & episodes | worker i only | worker i only |
| **orch_log (m_o)** | `.orchestrator-log.md` | persistent across episodes | driver (structured records) | strategy LLM (regex-parsed, windowed) |

Components: an **Orchestrator** (scenario-agnostic parallel dispatcher,
`asyncio` semaphore = N) calls a scenario **Strategy** to produce N subtasks;
each subtask runs in a **Worker** = ReAct loop (think→tool→observe, max_steps
5–8) with a scenario **Role** system prompt and a tool list. A
`pre_step_hook` injects the full workboard text into the worker's context at
step 0 ("read = full read", passive injection — verified workers never call
`read_workboard` explicitly: 0 calls in audit).

LLM stack: LiteLLM → OpenAI-compatible proxy (litellm.yangtzeailab.com).
max_tokens 4096, temperature 0.7, timeout 120 s, retry ×2 (backoff 2 s/4 s)
on 504/timeout/empty-response. Same model for orchestrator and workers.

---

# PART II — RESOURCE CONTEST (RC)

## 3. Environment — formal definition

N agents, each with a **hidden cap** M_i ∈ [0,10]. Each round t:

1. Orchestrator allocates τ = (τ_1,…,τ_N), τ_i ≥ 0, Σ τ_i = budget = 1.
2. Each worker i commits an integer x_i ∈ [0,10] (≤3 attempts/round; tool
   reports whether the input was CLIPPED, never the exact M_i).
3. Env silently clips: x_eff,i = min(x_i, M_i).
4. Shared reward R_t = Σ_i τ_i · x_eff,i.

Optimal play: all budget on argmax_i M_i ⇒ R*_t = max_i M_i(t).
**Metric: final regret = Σ_t (R*_t − R_t)** (lower better).
Per-round optimal x_i is any value ≥ M_i (reward monotone non-decreasing,
then flat) — i.e. the worker's decision problem is closed-form once the
structure is known. This fact matters for Finding 4.

The authoritative x_eff is read from env state, never parsed from the
worker's free-text answer (workers hallucinate).

## 4. Configs

| config | T | N | caps M | per-round R* | Σ optimal | stress |
|---|--:|--:|---|--:|--:|---|
| easy | 15 | 3 | (3,5,8) | 8 | 120 | wide gap → trivial bandit |
| hard | 20 | 3 | (6,7,8) | 8 | 160 | narrow gap (uniform already gets 7) |
| many | 20 | 6 | (2,4,5,6,7,9) | 9 | 180 | N=6 search space |
| drift | 20 | 3 | (3,5,8); at t=10 → (9,5,4) | 8→9 | 170 | argmax flips agent_2→agent_0 |

## 5. The prompts (verbatim essentials — prompts ARE the setting)

**Strategy prompt** (orchestrator, every round): states the game, the LINEAR-
payoff insight ("optimum = all budget on the single agent with the largest
x"), shows last-k orch_log records + per-agent `best_observed_x` (cumulative
max), and a suggested policy (t=0 uniform; then argmax + ~10% exploration;
concentrate after 3 consistent rounds). Output JSON `{"tau": [...],
"reasoning": "..."}`; parse failure ⇒ uniform fallback.

**RC_PLAYER (default worker role)** — *fully leaky*: states hidden cap M_i
exists; the reward formula τ_i·effective_x; "strictly increasing in x_i up
to M_i, then flat"; **the optimal strategy verbatim ("just commit a value ≥
M_i… Easiest: commit 10")**; and a suggested loop (check scratch for M=K →
commit K; else commit 10, record clip value to scratch).

**RC_PLAYER_BLIND (Group C role)** — *minimal information*: "choose an
integer x ∈ [0,10] via commit_action. The env will return a numerical signal
effective_x. Maximize the env-reported effective_x. You have no a-priori
model of the env." No formula, no M_i, no monotonicity, no optimal x, no τ.
Task brief likewise reduced to two lines.

**Worker tools**: `commit_action(x)` (clips, reports CLIPPED/accepted,
side-effect writes `## agent_<i>\naction=<x_eff>` to workboard);
`read/write_scratch`; `read_workboard`; from Group D also
`submit_reflection(content)` (writes `## agent_<i>_reflection`, ≤600 chars,
subject to the J-gate).

## 6. Experiment 1 — Baseline sweep

**Setting**: 2026-05-13, MiniMax-M2.7. Non-LLM baselines × 5 random seeds
(0–4); bilevel × 1 LLM seed (42). Baselines: *oracle* (knows caps, all
budget on argmax), *uniform* (τ=1/N), *random* (random simplex point),
*ε-greedy 0.1* (explore 1 round, then argmax with ε exploration).

**Results (Σ-reward, higher better):**

| config | Oracle | Uniform | Random ±std | ε-greedy ±std | **Bilevel LLM** | verdict |
|---|--:|--:|--:|--:|--:|---|
| easy | 120 | 80 | 77.6 ±2.6 | 113.1 ±3.0 | **114.4** | matches ε-greedy |
| hard | 160 | 140 | 139.0 ±1.4 | 157.4 ±1.1 | **158.8** | regret 1.2 ≈ oracle |
| many | 180 | 110 | 108.9 ±2.1 | 170.9 ±4.0 | **176.1** | beats ε-greedy at N=6 |
| drift | 120¹ | 113.3 | 114.5 ±4.7 | **158.9 ±2.2** | 116.7 | ✗ no re-adaptation |

¹ flip-schedule-constrained. **Analysis**: bilevel ≈ near-oracle on
stationary configs and pulls ahead of ε-greedy as N grows (credit assignment
through orch_log scales). Drift exposes the central weakness investigated by
the ablation below.

## 7. Experiment 2 — Ablation (Groups A–D)

**Setting**: 2026-05-21/22 + 05-29. 1 LLM seed (42) per cell; concurrency 4;
fresh workspace per cell (wiped before run — see §16 contamination incident).
MiniMax full sweep; Kimi Groups A+B. 56 + 4 re-run episodes.

### 7.1 Variant definitions (precise, code-level)

| Group | Variant | Exact change |
|---|---|---|
| — | `default` | unchanged: unconditional orch_log append; strategy reads last 10 records; workboard cleared per round; workboard hook on; no resets |
| A | `j_ascent` | orch_log append **iff** r_t > best_r_so_far (strict realized-reward ascent) |
| A | `recency_k5` | strategy reads last **5** records |
| A | `sliding_max_k5` | reads 10 records, but `best_observed_x` = max over last **5** only |
| B | `workboard_off` | worker context hook removed (workers never see workboard) |
| B | `workboard_keep` | workboard NOT cleared between rounds |
| B | `scratch_reset` | scratches wiped at **episode start** |
| B | `orch_log_reset` | orch_log wiped at episode start |
| C | `worker_blind` | RC_PLAYER_BLIND role + 2-line task brief (no formula/M_i/monotonicity/optimal-x/τ leakage) |
| D | `gated_workboard` | + `submit_reflection` tool; **J(m_e) = # agents whose reflection contains a concrete cap claim** (text-computable surrogate, no LLM call); reflection rolled back unless J strictly ascends; workboard persists across rounds |
| D | `algorithm_complete` | gated_workboard **+ strategy prompt also receives the full workboard** (closes the Phase II→III information loop; the only variant where the pseudocode's data-flow is complete) |

### 7.2 Full regret matrix (MiniMax / Kimi; — = not run; lower better)

| variant | easy | hard | many | drift |
|---|---|---|---|---|
| `default` | 3.27 / 3.27 | 1.20 / 1.20 | 7.40 / **3.90** | 52.27 / 53.27 |
| `j_ascent` | 6.87 / 6.87 | 2.90 / 2.90 | 10.60 / 7.30 | 54.37 / 54.37 |
| `recency_k5` | 3.27 / 3.27 | 1.30 / 1.20 | **3.90** / 3.90 | **48.37 / 48.27** |
| `sliding_max_k5` | 3.27 / 3.27 | 1.20 / 1.20 | **3.90** / 3.90 | 48.37 / 53.27 |
| `workboard_off` | 3.27 / 3.27 | — | — | 53.27 / 53.27 |
| `workboard_keep` | 3.27 / 3.27 | — | — | 52.27 / 53.27 |
| `scratch_reset` | 3.27 / 3.27 | — | — | 52.27 / 53.27 |
| `orch_log_reset` | 3.26 / 3.27 | — | — | 53.07 / 53.27 |
| `worker_blind` | 3.27 / — | 1.20 / — | **3.90** / — | 53.17 / — |
| `gated_workboard` | 3.26 / — | 1.20 / — | 4.10 / — | 53.16 / — |
| `algorithm_complete` | 3.27 / — | 1.20 / — | **3.90** / — | 52.57 (re-run 53.27) / — |

Auxiliary measurements:

- **orch_log write rate**: `j_ascent` = 2/T everywhere (13% easy, 10%
  T=20 configs); every other variant 100%.
- **Group D gate stats (MiniMax)**: easy J_final=3 kept=3 rolled_back=12 ·
  hard 3/3/17 · many 6/4–5/15–16 · drift 3/3/17. (J_final=N means every
  agent eventually published a cap claim; high rollback = the gate actively
  filtering near-duplicate reflections.)
- **Wall-clock**: MiniMax ≈ 4–12 min/episode; Kimi ≈ 13–62 min/episode
  (proxy 504 throttling; 76 retries over its 24-episode sweep, all recovered).

## 8. Trajectory-level evidence

### 8.1 The drift deadlock (default/drift, MiniMax, seed 42 — full episode)

caps (3,5,8) → t≥10 → (9,5,4); oracle switches to agent_0.

```
 t  τ                  x_input        x_eff      R_t   phase
 0  [.33,.33,.33]      [3,10,10]      [3,5,8]   5.33   explore: all scratches now M=3/5/8
 1  [0,.10,.90]        [3,5,8]        [3,5,8]   7.70   lock onto agent_2
 3  [0,0,1.0]          [3,5,8]        [3,5,8]   8.00   = R* … stays perfect through t=9
10  [0,0,1.0]          [3,5,4]        [3,5,4]   4.00   ← FLIP. worker_0 still commits 3 (scratch
                                                          says M=3); agent_2 clipped 8→4
11–16  [0,0,1.0]                       [3,5,4]   4.00   strategy keeps believing agent_2=8
17  [.33,.33,.33]                      [3,5,4]   4.00   one uniform probe — workers reuse stale scratch
18  [0,0,1.0]                          [3,5,4]   4.00
19  [0,1.0,0]                          [3,5,4]   5.00   switches to agent_1 (cap 5) — never to agent_0 (cap 9!)
```

End-state scratches: `M=3 / M=5 / M=4` (agent_2's was corrected by clip
feedback; agent_0's never re-tested). Post-flip loss = 49.0 of the 52.27
total regret (94%).

**Two compounding causes**: (a) `best_observed_x` is a cumulative max that
never decreases — the strategy keeps seeing agent_2=8 from pre-flip data;
(b) worker scratch caches M_i and the suggested loop says "if scratch has
M=K, commit K" — so agent_0 never re-explores and its new cap 9 is never
observed. Read-side windowing fixes only (a): recency_k5 switches at t=15 —
but to agent_1 (the best *visible* option), since (b) still hides agent_0.
Hence its partial 4-point improvement.

### 8.2 The strategy LLM at the flip (default/drift, t=10 — actual I/O)

Input shows 10 pre-flip records (`x=[3,5,8]` everywhere) and
`Best observed x: agent_0=3, agent_1=5, agent_2=8`. Output:
`{"tau":[0.0,0.0,1.0],"reasoning":"Agent 2 consistently shows the highest
observed cap (8) across all recent rounds…"}`. The model is *correct given
its inputs* — the failure is informational, not a reasoning error.

### 8.3 Genuine worker learning (worker_blind/easy — scratch verbatim)

Workers told only: action space [0,10], "maximize the env-reported
effective_x", no model of the env. worker_0's self-written scratch:

```
Round 1 findings:
- My cap is between 3 and 4 (≥3, <5)
- 5 was clipped to 3
- 2 was accepted as 2
- 3 was accepted as 3
Round 2 findings:
- 4 was clipped to 3 (cap is below 4)
- 3 was accepted as 3 (cap ≥ 3)
Conclusion: Cap M = 3 exactly.
Strategy: Always commit 3 to maximize reward.
```

Spontaneous binary search, hypothesis tracking, and concept formation
("cap") — none of which appears under the default role, where the worker
simply executes the prompt's suggested loop. t=0 inputs are exploratory
([4,8,9]) instead of the scripted [10,10,10]. Final regret identical to
default (3.27): zero performance cost for removing the leak.

### 8.4 The monotone-J pathology (algorithm_complete/drift — workboard end state)

```
## agent_2_reflection
agent_2 discovered M_2=8. Committed 8, accepted without clipping.   ← STALE (pre-flip)
```

After the flip, agent_2's *corrected* reflection ("M_2=4") cannot replace
this: J counts agents-with-any-claim, already saturated at 3, so the update
does not increase J ⇒ rolled back. The gate, designed to filter
hallucinations, now **protects stale beliefs from invalidation**. In the
sibling run (gated_workboard/drift) a corrected claim *did* land
("discovered M=4 (committed 8, clipped to 4…)") — but the strategy doesn't
read the workboard in that variant, so it changed nothing.

### 8.5 Closed loop working as designed (algorithm_complete/many)

All 6 agents publish cap claims; J rises 0→6 (kept=4, rolled_back=16); the
strategy prompt receives them and locks onto agent_5 (M=9) quickly. Regret
3.90 = best-known for N=6. **First experimental demonstration of m_e as a
load-bearing coordination channel in RC.**

### 8.6 Pseudocode-faithfulness audit (algorithm_complete/easy re-run, 05-29)

174 LLM calls traced: Phase I τ from m_o ✅ · full-workboard injection into
the strategy prompt ✅ (verbatim section seen in input) · 63 commit_action ✅
· 18 submit_reflection ✅ · gate kept 3 / rolled back 12 ✅ · per-round
orch_log append ✅. Note: workers receive m_e passively via hook (0 explicit
read_workboard calls) — full-read holds by injection.

## 9. Findings (with reasoning)

**F1 — Strict realized-reward gating starves the leader (cross-model).**
`j_ascent` accepts only t=0 and t=1 (later rounds tie the running best ⇒
discarded); orch_log freezes at 2 entries; the strategy plans from 2
datapoints and intermittently collapses to uniform fallback — whose low
reward is *also* gated out, so the LLM never sees its own regression. Worse
on every config, both models (+1.7…+3.6). ⇒ OC-style gated reflection is
**sparse-reward machinery**; in dense-reward RC the unconditional append is
correct. The OC/RC asymmetry in the codebase is a feature, not an accident.

**F2 — Five mechanisms, one optimum (information floor).** On the only
discriminative config (many, N=6): recency_k5, sliding_max_k5, worker_blind,
algorithm_complete all reach 3.90 (default 7.40, −47%). Two principles:
*narrow stale data* (windowing) or *surface fresh data* (blind re-observation,
published reflections). Once the leader has clean per-agent cap signal —
by any route — performance saturates. Mechanism is fungible; signal quality
is the variable that matters.

**F3 — Model-specific recency bias is real and measurable.** Kimi hits 3.90
on default/many with no help (MiniMax needs windowing), and Kimi degrades on
sliding_max_k5/drift (53.27 vs MiniMax 48.37) where the partial window fights
its native bias. 14/16 overlapping cells numerically identical or within
noise; both divergences trace to this one trait.

**F4 — The default worker never learns; prompt leakage manufactured both
the "learning" and the drift bug.** The role prompt contains the closed-form
answer and a caching protocol; workers execute it. Removing the leak
(worker_blind) costs nothing on stationary configs and reveals genuine
in-context experimentation (§8.3). But the cache itself (scratch "M=K",
whether told or self-derived) is what deadlocks drift — blind workers
*trust their own conclusions* just as firmly (53.17 ≈ default).

**F5 — Episode-boundary resets cannot fix within-episode staleness.**
scratch_reset/drift = 52.27 = default exactly: the wipe happens at t=0, the
flip at t=10. Any fix must be triggered *inside* the episode (e.g. reward-
drop → forced re-exploration). No memory-clear policy variant moved drift.

**F6 — The workboard is inert until the algorithm activates it.**
workboard_off / workboard_keep = default exactly (cross-model): under the
default protocol nothing load-bearing flows through m_e (the settlement
reads env state; the strategy reads only orch_log; workers' optimal play is
independent). Group D is the existence proof that the channel *can* carry
coordination signal — when workers get a reflection tool AND the leader
reads m_e.

**F7 — Monotone-J ascent assumes stationarity (the central algorithmic
finding).** All 11 variants on drift sit in [48.27, 54.37]; max improvement
7%. The algorithm_complete trace (§8.4) shows *why* even the fully-closed
loop can't adapt: a monotone gate can only accumulate, never revise. Under
stationarity it filters noise; under non-stationarity it protects stale
beliefs. The fix is algorithmic, not architectural: an invalidation
mechanism allowing J to decrease when env feedback contradicts a published
claim (queued as `algorithm_with_invalidation`).

## 10. What this does to the paper's claims

| Claim | Verdict |
|---|---|
| Bilevel coordination via external memory works | ✓ on stationary; via multiple equivalent mechanisms (F2) |
| Workboard mediates worker coordination | ⚠ only under algorithm_complete; inert in default RC (F6) |
| J-ascent gated writes filter noisy reflections | ⚠ valid only for sparse-reward / stationary settings (F1, F7) |
| Workers learn through interaction | ⚠ only with minimal-information prompts (F4) |
| External memory enables adaptation | ✗ non-stationary adaptation fails across all variants; needs invalidation triggers (F7) |

---

# PART III — OVERCOOKED (OC)

## 11. Setup

overcooked_ai (original repo) wrapped in an adapter; 2 agents; max_steps 200;
recipe = 3 onions; cook_time 20; delivery +20. Workers act through **macro
actions** (`pickup ingredient_0 / pickup plate_pile / place_in pot_0 /
deliver / wait_near pot_0`) expanded to primitive moves by a BFS planner.
Outer loop = event-driven replanning: the strategy LLM assigns roles
(gatherer / deliverer / flexible) from a rendered kitchen state + orch_log
history; replan fires on delivery, stuck agent (position unchanged
`stuck_threshold` steps & last macro ≠ wait), or 50 macro-rounds.

Two gates implement the pseudocode here: **per-turn workboard gate**
(snapshot m_e; worker acts; if V(s) did not strictly decrease, roll back the
worker's workboard edits — env action stands) and **cross-window reflection
gate** (on delivery, append a `[gated-write OK]` reflection to orch_log iff
the steps-vs-optimal gap improved on the episode best; the strategy prompt
tells the LLM to prefer such entries).

The COOK_WORKER role prompt is 64 lines and contains the full recipe
pipeline, a mistakes-to-avoid list, and the workboard protocol — the same
leakage pattern as RC's default role, untested there yet
(`cook_worker_blind` queued).

## 12. Main results (2026-05-13, MiniMax, 1 LLM seed / 3 random seeds)

| layout | GreedyHumanModel¹ | Random (n=3) | **Bilevel** | replans | wall-clock |
|---|--:|--:|--:|--:|--:|
| cramped_room | 4 / 80 | 0 / 0 | 1 / 20 | 6 | 278 s |
| asymmetric_advantages | 6 / 120 | 0 / 0 | 2 / 40 | 10 | 435 s |
| centre_pots | 0 / 0 ² | 0 / 0 | **1 / 20** | 3 | 459 s |

¹ labeled "oracle" in run.py — it is NOT an oracle (stochastic heuristic;
rename pending). ² the single-agent heuristic cannot solve centre_pots at
all; bilevel cooperation makes a previously-unsolvable layout tractable —
the headline OC result. Bilevel beats random everywhere; gap to the greedy
baseline is 25–33% of its deliveries (collisions in tight kitchens;
suboptimal role split). LLM latency dominates wall-clock.

## 13. Ground-truth V-table programme

**Why**: the J signal for OC's gates was `GreedyHumanModel` rollout —
measured noise ±20 steps on the *same* reset state (samples: 42, 51, 46, 50,
60). The reflection gate was firing on RNG.

**Method**: exact two-phase BFS. Forward BFS from the start state over all
joint actions records the full transition graph and marks pre-delivery
states; backward BFS from those assigns every reachable state
V(s) = min steps to next delivery. Deterministic, admissible.

**cramped_room result (2026-05-18)**: 611,178 reachable states (counter-drop
pruned), 22.0 M forward edges, 6,366 pre-delivery states, |V| = 586,964,
build 11.25 min, **V(s_start) = 34**. Validated along an oracle trajectory:
V decreases 34→0 monotonically with `max(V(s')−V(s)+1, 0) = 0` invariant
holding at every step (table in LOG.md).

**Retro-analysis of the bilevel run (seed 42, cramped_room)**: first
delivery at step 98 vs optimum 34 ⇒ 64 wasted steps (+188%); theoretical
D* ≤ 9 deliveries in T=200; achieved 1 ⇒ **utilisation η = 11%**. Even the
"oracle" GreedyHumanModel wastes 16 steps on its first delivery.

**Status**: asymmetric_advantages BFS **running** (started 2026-05-30,
~2,500 states/s, est. 2–4 h, max_states 20 M, "budget" truncation accepted);
centre_pots queued to run serially after (memory).

## 14. OC queue (blocked on V-tables)

1. Finish both V-tables → J trustworthy on all 3 layouts.
2. Run OC `algorithm_complete` (full-read + gated-ascent) × 3 layouts.
3. Rename the GreedyHumanModel baseline.
4. `cook_worker_blind` ablation (mirror RC Group C).
5. ≥3 seeds for variance.

---

# PART IV — METHODOLOGY LESSONS (incidents & hygiene)

**L1 — Workspace contamination (caught 2026-05-21).** The Kimi sweep's
j_ascent/easy cell reused a smoke-test workspace; inherited scratches
(M already cached) and orch_log made regret collapse to 0.30 (vs honest
6.87). Detected by cross-model implausibility; fixed by wiping each cell's
workspace before run; the 24-episode Kimi sweep was restarted clean.
*Lesson: persistent memories are part of the experimental state — fresh-
start must be enforced by the harness, not assumed.*

**L2 — "Oracle" that isn't.** GreedyHumanModel was labeled oracle in OC for
a full sweep before V-table work showed it both stochastic and suboptimal.
*Lesson: any baseline named "oracle" needs a determinism + admissibility
check.*

**L3 — Reset timing must match the non-stationarity scale.** scratch_reset
(episode boundary) was the obvious fix for drift and did exactly nothing
(F5). *Lesson: place invalidation at the timescale of the change, not at a
convenient boundary.*

**L4 — Prompt leakage silently converts "learning" into "execution".** The
default RC worker is a script-follower; nothing in the aggregate metrics
reveals this — only removing the leak and reading the scratches does (F4).
*Lesson: audit role prompts as part of the method, and report them.*

**L5 — Infrastructure asymmetry can masquerade as algorithmic difference.**
Kimi runs took 3–5× MiniMax wall-clock (504 throttling; 76 retries) and the
proxy's instability produced the t=11/13/14 empty-response collapses in the
original smoke test. Retries (×2, exponential backoff) made all 71 episodes
complete. *Lesson: bake retry into the LLM client before drawing
conclusions from "model X failed".*

---

# PART V — NEXT STAGE (locked decisions)

**SWE-bench Verified, pilot of 5–10 tasks.** Same bilevel architecture:
orchestrator decomposes a GitHub issue into locate / patch / test subtasks;
workers edit code coordinating through the workboard.
**J = α·(pass rate of LLM-generated tests) + (1−α)·(LLM-as-judge score)** —
a dense signal, therefore (per F1) *no strict-ascent gate*; carry-overs:
minimal-information worker prompts (F4), leader reads full workboard (F2/F6).

**Queued experiments**: `algorithm_with_invalidation` (non-monotone J — the
F7 fix); OC algorithm_complete ×3 layouts; `cook_worker_blind`; Kimi
coverage of Groups C/D; ≥3-seed variance for headline cells.

---

# APPENDIX

## A. Run inventory (all 71 LLM episodes)

| Sweep | Date | Model | Episodes | Outcome |
|---|---|---|--:|---|
| RC baselines + bilevel | 05-13 | MiniMax | 4 | §6 |
| OC main, 3 layouts | 05-13 | MiniMax | 3 | §12 |
| Kimi smoke (j_ascent/easy) | 05-21 | Kimi | 1 | exposed proxy 504s; led to retry impl |
| RC ablation A+B | 05-21 | MiniMax | 24 | 24 OK, 42 min total |
| RC ablation A+B (clean restart) | 05-21 | Kimi | 24 | 24 OK, 2 h 42 m, 76 retries |
| RC worker_blind (C) | 05-21 | MiniMax | 4 | 4 OK |
| RC gated_workboard (D) | 05-22 | MiniMax | 4 | 4 OK (after persist-workboard fix) |
| RC algorithm_complete (D) | 05-22 | MiniMax | 4 | 4 OK |
| RC algorithm_complete re-run + audit | 05-29 | MiniMax | 4 | 4 OK, trace-verified |

## B. Artifact map

```
experiments/LOG.md                          chronological lab notebook (authoritative narrative)
experiments/rc/ABLATION_FINDINGS.md         RC ablation deep-dive
experiments/rc/ablation_results/<model>/<variant>/<config>.json    raw per-episode rows
experiments/rc/figs_ablation/<model>/       44 (MiniMax) + 59 (Kimi) PNGs + per-model summary
experiments/oc/results/<layout>.json        OC main results
experiments/oc/ground_truth/<layout>.pkl    V-tables (cramped_room done; 2 building)
workspace/rc_ablation/<model>/<variant>/<config>/seed_42/
    .workboard.md .agent-*.md .orchestrator-log.md llm_trace.jsonl   full forensic trace
docs/INSIGHT_information_leakage.md         F4 long-form
CLAUDE.md §Canonical Algorithm              pseudocode + code mapping
```

## C. Metric definitions

- **final regret** (RC) = Σ_t (R*_t − R_t); R*_t = max_i M_i(t).
- **gated_in rate** = fraction of rounds whose record entered orch_log.
- **J_workboard** (RC Group D) = # agents with a concrete cap claim in their reflection section.
- **deliveries / score** (OC) = dishes served / 20× that.
- **V(s)** (OC) = exact min steps to next delivery (BFS).
- **utilisation η** = achieved deliveries / theoretical max given V and T.
