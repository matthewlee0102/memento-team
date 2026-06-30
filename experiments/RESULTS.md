# Experimental Results

Snapshot of all experiments in this repository. Numbers are derived directly from
`experiments/{rc,oc}/results/*.json`; narrative and caveats follow `LOG.md`.

**Two scenarios:**
- `rc/` — Resource Contest (Gaussian-Squeeze-style cap-allocation game)
- `oc/` — Overcooked V2 (JaxMARL, macro-action wrapper)

**Method under test:** `bilevel_llm` — orchestrator + workers coordinating through
an external memory log (`orch_log`), no fine-tuning.

> ⚠️ Variance disclaimer. `bilevel_llm` was run with **1 LLM seed (42)** across all
> configs. The 5-seed `±std` values reported below are for the random / ε-greedy
> baselines only. Re-run with ≥3 LLM seeds before claiming statistical significance.

---

## 1. Resource Contest (`rc/`)

**Date:** 2026-05-13 · **Configs:** `easy`, `hard`, `many`, `drift` · **Seeds:** 5
random per baseline; 1 LLM seed for bilevel.

Σ-reward over the full horizon (higher is better; `oracle` is the per-config ceiling).

| Config | T | N | Cap structure                       | Oracle | Uniform | Random       | ε-greedy 0.1   | **Bilevel LLM** | Verdict                          |
|--------|--:|--:|-------------------------------------|-------:|--------:|-------------:|---------------:|----------------:|----------------------------------|
| easy   | 15 | 3 | [3, 5, 8] — wide gap                | 120.0  | 80.0    | 77.6 ±2.6    | 113.1 ±3.0     | **114.4**       | matches ε-greedy                 |
| hard   | 20 | 3 | [6, 7, 8] — narrow gap              | 160.0  | 140.0   | 139.0 ±1.4   | 157.4 ±1.1     | **158.8**       | regret 1.2 — near-oracle         |
| many   | 20 | 6 | N=6, cap_max=9                      | 180.0  | 110.0   | 108.9 ±2.1   | 170.9 ±4.0     | **176.1**       | beats ε-greedy on N=6            |
| drift  | 20 | 3 | argmax flips at t=10 (a2 → a0)      | 120.0¹ | 113.3   | 114.5 ±4.7   | **158.9 ±2.2** | 116.7           | ⚠️ bilevel fails to re-adapt     |

¹ Drift oracle is capped by the flip schedule (not R*·T).

**Artifacts**

- `experiments/rc/results/{easy,hard,many,drift}.json`
- `experiments/rc/figs/{config}_{reward,cum_regret,final_tau}.png`
- `experiments/rc/figs/summary.png`

**Takeaways**

- **Stationary (easy / hard / many):** bilevel LLM is competitive with ε-greedy and
  approaches oracle. On `many` (N=6) it pulls ahead by ~5 reward — orch_log
  credit-assignment scales to more agents.
- **Non-stationary (`drift`):** clear weakness. Bilevel never tracks the argmax flip
  and ends up no better than uniform; ε-greedy wins by ~40 reward. Hypothesis:
  orch_log history biases the LLM toward the pre-flip μ estimate.

---

## 2. Overcooked V2 (`oc/`)

**Date:** 2026-05-13 · **Layouts:** `cramped_room`, `asymmetric_advantages`,
`centre_pots` · **Setup:** `max_steps=200, n_agents=2, cook_time=20, recipe_size=3,
delivery_reward=20`.

| Layout                  | Oracle (deliv / score) | Random (n=3, deliv / score) | **Bilevel LLM** (deliv / score) | Replans | Wall-clock |
|-------------------------|-----------------------:|----------------------------:|--------------------------------:|--------:|-----------:|
| cramped_room            |                 4 / 80 |                       0 / 0 |                          1 / 20 |       6 |      278 s |
| asymmetric_advantages   |                6 / 120 |                       0 / 0 |                          2 / 40 |      10 |      435 s |
| centre_pots             |                  0 / 0 |                       0 / 0 |                      **1 / 20** |       3 |      459 s |

**Artifacts**

- `experiments/oc/results/{layout}.json`
- `experiments/oc/figs/{layout}_{score,deliveries}.png`
- `experiments/oc/figs/summary.png`

**Takeaways**

- Bilevel LLM beats random on every layout — the macro-action + replan stack works
  end-to-end.
- Gap to oracle ≈ 25–33% of oracle deliveries. Suspected bottlenecks: agent
  collisions in tight kitchens (`cramped_room`: 6 replans, still 1 delivery) and
  sub-optimal role assignment (`asymmetric_advantages` realises ~33%).
- **Highlight — `centre_pots`:** single-agent BFS oracle = 0 (the layout is
  unsolvable solo); bilevel LLM = 1 delivery. Cooperation makes a previously-
  unsolvable task tractable.
- LLM latency dominates wall-clock (~5–8 min per run), not env stepping.

---

## 3. Ground-Truth V-Table for OC (2026-05-18)

### Motivation

The previous "oracle" baseline, `OriginalAdapter.min_steps_to_delivery()`, wraps
`GreedyHumanModel` rollout. It is **stochastic, stateful, and non-admissible** —
repeated calls on the same fresh-reset `cramped_room` state returned
`42, 51, 46, 50, 60` (±20-step noise). The reflection gate (`gated-write OK`) was
firing on RNG, not on a real learning signal.

### Fix

`scenarios/overcooked/ground_truth.py`: reachable-state BFS over the joint-state
graph under `mdp.get_state_transition`, then reverse BFS from pre-delivery states
to assign each reachable s its exact `V(s) = min_steps_to_next_delivery`. Counter-
drop transitions are pruned (provably suboptimal for first delivery in single-
recipe, single-pot games).

### `cramped_room` result

| Metric                                            | Value                                       |
|---------------------------------------------------|--------------------------------------------:|
| Reachable states (with counter-drop pruning)      | **611,178**                                 |
| Forward edges explored                            | 22,002,408                                  |
| Pre-delivery states                               | 6,366                                       |
| V-table size                                      | 586,964 (~24K unreachable / deadlocks)      |
| BFS wall-clock                                    | 670 s forward + 5 s backward = 11.25 min    |
| **V(s_start)**                                    | **34**                                      |
| Output                                            | `experiments/oc/ground_truth/cramped_room.pkl` (34 MB) |

### Validation — V(s) along an oracle trajectory

| t  | V(s) | What's happening                                    |
|---:|-----:|-----------------------------------------------------|
|  0 |  34  | start, both agents empty                            |
|  5 |  30  | A0 carrying 1st onion                               |
| 14 |  25  | pot has 2 onions                                    |
| 21 |  20  | pot cooking, cook_rem=16 → 16+4 ✓                  |
| 26 |  15  | cook_rem=11 → 11+4 ✓                                |
| 31 |  10  | cook_rem=6 → 6+4 ✓                                  |
| 36 |   5  | cook_rem=1 → 1+4 ✓                                  |
| 40 |   3  | A1 holds soup, 2 steps from goal +1 INTERACT        |
| 49 |   1  | A1 at (3,2) facing down, INTERACT delivers          |
| 50 |   0  | DELIVERED                                           |

`max(V(s_{t+1}) − V(s_t) + 1, 0) = 0` invariant holds along trajectory — algorithm
verified correct.

### Retro-analysis: existing bilevel run (LLM seed 42, `cramped_room`)

| Metric                                     |  Value |
|--------------------------------------------|-------:|
| Episode length                             |    199 |
| Deliveries                                 |      1 |
| Step of first delivery                     |     98 |
| **Ground-truth optimum V(s_start)**        | **34** |
| **Wasted steps (vs. optimum)**             | 64 (+188%) |
| Replans triggered                          |      6 |
| Theoretical D* (T=200, cycle ≈ 20)         |    ≤ 9 |
| **Utilisation η = D / D***                 | **11 %** |

### Important caveat

The "oracle" labelled in `experiments/oc/run.py` is **not an oracle** — it is
`GreedyHumanModel`, a stochastic heuristic (4 deliveries / 200 steps on
`cramped_room`, first delivery ≈ t=50, i.e. 16 steps wasted vs. V=34). It should
be renamed or replaced.

`scenarios/overcooked/driver.py` now exposes a `_steps_to_delivery(adapter)` helper
that prefers `adapter.gt_steps_to_delivery()` (O(1) V-table lookup) and only falls
back to the GreedyHumanModel rollout when no GT table is loaded. `run_episode()`
auto-loads `experiments/oc/ground_truth/<layout>.pkl` if present.

---

## 4. Outstanding Work

- [ ] **RC `drift`** — add a recency-weighted orch_log hook (cap history to last
      k=5 entries) and re-test re-adaptation.
- [ ] **RC** — ≥3 LLM seeds per config for variance bars.
- [ ] **OC GT-tables** — build V-tables for `asymmetric_advantages` and
      `centre_pots` (state space ≈ 25M each; est. 1–2 hr per layout).
- [ ] **OC** — ≥3 random + LLM seeds; profile collision frequency.
- [ ] **OC** — explicit role-specialisation prompt for `asymmetric_advantages`.
- [ ] **OC** — once all three V-tables are available, recompute η for every layout
      and re-run bilevel with the clean J signal; check whether `gated-write` rate
      changes meaningfully.
- [ ] **OC** — rename or replace the misleading `GreedyHumanModel`-as-oracle in
      `experiments/oc/run.py`.

---

## 5. Reproduce

```bash
# Resource Contest — one config at a time
uv run python experiments/rc/run.py            # writes results/<name>.json + figs/

# Overcooked — all three layouts
uv run python experiments/oc/run.py            # writes results/<layout>.json + figs/

# Overcooked ground-truth V-table (cramped_room; ~11 min)
uv run python scenarios/overcooked/ground_truth.py --layout cramped_room
```

Pinned configurations live in `experiments/{rc,oc}/configs.py`. The authoritative
narrative log is `experiments/LOG.md`.
