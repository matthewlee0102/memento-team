# Resource Contest — Design

**Date:** 2026-04-16 (revised 2026-05-13)
**Branch:** `game`
**Depends on:** milestones 1–4 (bilevel architecture, worker stack, hooks, retrieval)
**Replaces:** Gaussian Squeeze scenario (`scenarios/gaussian_squeeze/`)
**Status:** Locked-in design.

## Goal

Replace Gaussian Squeeze with a cleaner **Resource Contest** scenario that exercises the bilevel architecture:

1. **Upper level** (Orchestrator): allocate a fixed budget τ across N agents. Discover which agent has the highest hidden capacity, then concentrate budget there.
2. **Lower level** (Workers): each agent has a hidden personal cap `Mᵢ`; picks `xᵢ ∈ {0, …, Mᵢ}` from experience.
3. Across T timesteps the orchestrator solves a **multi-armed bandit** with side observations.

## Non-Goals

- Beating RL baselines. Architecture demo, not benchmark.
- Complex lower-level strategy. Discovery of `Mᵢ` is the only nontrivial bit.
- Continuous actions. Integer-only.

## The Game

### Parameters

| Symbol | Meaning | Default |
|--------|---------|---------|
| `N` | Number of agents | 3 |
| `T` | Number of timesteps | 15 |
| `C` | Total budget (`Σ τᵢ = C`) | 1.0 |
| `Mᵢ` | Agent i's hidden cap | `[3, 5, 8]` |
| `x_max` | Visible upper bound on action input | 10 |

### Payoff (linear)

```
reward_t = Σᵢ τᵢ · xᵢ
```

with `τᵢ ≥ 0`, `Σ τᵢ = C`, `xᵢ ∈ {0, 1, …, x_max}`. The env silently clips
`xᵢ` to `min(xᵢ, Mᵢ)` (soft reject — see "Reject protocol" below).

**Why linear instead of `exp(τx)`:** angle-corner optimum is identical (KKT
gives all-weight-on-`argmax Mᵢ` under either formulation), but linear keeps
reward in the range `[0, max Mᵢ]` so LLM prompts and regret plots are
human-readable. Exponential reward blows up to `e^{C·Mᵢ}` and makes
prompt-readable history impossible.

### Optimal solution

- **Lower level:** `xᵢ = Mᵢ` is dominant (reward monotone in `xᵢ` since `τᵢ ≥ 0`).
- **Upper level:** `Σ τᵢ · Mᵢ` is linear in τ over the simplex `Σ τᵢ = C`,
  so the maximum is at a vertex — put all `C` on `argmax Mᵢ`.
- **Optimal reward per round:** `R* = C · max(Mᵢ)`. Default: `1.0 · 8 = 8.0`.

### Reject protocol (soft)

Agent calls `commit_action(x)` at most **3 times per round**. Each call returns:
- `accepted: True` and the effective `x` used (`= min(x, Mᵢ)`) — but the agent
  is told only whether it was clipped, not the value of `Mᵢ`.
- After 3 attempts the last clipped value is final.

This lets the agent **binary-search** their cap inside one round (3 attempts
suffice for `x_max=10` since `⌈log₂(11)⌉ = 4`, and we accept ε-suboptimality
on the very first round of exploration). After the first round the agent
knows `Mᵢ` exactly and commits it directly.

### Information sets

| Who | Sees |
|-----|------|
| Orchestrator | `(τₜ, xₜ, reward_t)` for past rounds. **NOT** `Mᵢ`. |
| Agent i | `τᵢ` for current round + own past `(x, accepted)` outcomes. **NOT** any other agent's `xⱼ` or `Mⱼ`. |
| Workboard | Per-round committed `xᵢ` for transparency (orchestrator reads this). |

## Regret / loss metric

For every method we report:

- **per-round regret** `g_t = R* − reward_t = C·max(Mᵢ) − reward_t`
- **cumulative regret** `G_T = Σₜ g_t`  ← headline bandit metric
- **simple regret** `r_simple = R* − mean(reward_{last 3 rounds})`  ← did we converge?

Oracle has `G_T = 0` (lower bound). A method that never updates τ (uniform)
has linear cumulative regret. A good bandit should be sub-linear in T.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│ Orchestrator (per timestep t)                                    │
│   1. RCStrategy.decompose(task, ctx):                            │
│        - Read orch_log: prior (τ, x, reward) records             │
│        - LLM call: propose τ vector (Σ = C)                      │
│        - Return N Subtask(i, "you are agent i, τᵢ=...")          │
│   2. asyncio.gather over N workers, shared workboard             │
│   3. Aggregate final_answers → x_vec                             │
│   4. reward = Σ τᵢxᵢ                                             │
│   5. Append to orch_log                                          │
└──────────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │  Worker 0    │  │  Worker 1    │  │  Worker 2    │
    │  τ₀, M₀=3   │  │  τ₁, M₁=5   │  │  τ₂, M₂=8   │
    └──────────────┘  └──────────────┘  └──────────────┘
```

### Memory tiers (unchanged from GS)

| Tier | Owner | Persistence | Content |
|------|-------|-------------|---------|
| `orch_log` | Orchestrator | Across episode | `{t, τ, x, reward}` per round |
| `workboard` | All | Per-timestep | Each agent's committed action |
| `agent_scratch[i]` | Worker i | Across episode | Discovered `Mᵢ`, recent attempts |

### Worker role (RC_PLAYER)

System prompt tells the agent:
- "You are agent `i`. Hidden cap `Mᵢ` ∈ [0, 10] — find it by trial."
- "Each round: read scratch (does it record your cap?) → if known, commit it; if not, binary-search via commit_action."
- "Reward you contribute = τᵢ · min(x, Mᵢ). Maximize it. The orchestrator already gave you τᵢ."
- "Tools: read_scratch, write_scratch, commit_action."

After the first successful run, scratch contains `M_i = X` and every subsequent
round becomes a single `commit_action(M_i)` call. The interesting learning
shifts to the orchestrator.

### Orchestrator strategy (RCStrategy)

Prompt (concise):
- "Budget C across N agents. Past rounds: τ, x, reward."
- "Reward = Σ τᵢxᵢ. To maximize, concentrate τ on the agent with largest `xᵢ`."
- "Output JSON: `{tau: [...], reasoning: '...'}` with `sum(tau) = C`."

## Baselines

We compare four methods on the same env / same `Mᵢ`:

| Method | Upper level | Lower level | Expected `G_T / T` |
|---|---|---|---|
| **uniform** | `τᵢ = C/N` every round | optimal `xᵢ = Mᵢ` (oracle agent) | `C · (max M − mean M)` (constant) |
| **random** | sample `τ ~ Dirichlet(1ⁿ)` | optimal `xᵢ = Mᵢ` | same expectation as uniform |
| **ε-greedy bandit** | non-LLM: estimate `M̂ᵢ` from `xᵢ` observations, ε=0.1 exploration, else `argmax M̂ᵢ` | optimal `xᵢ = Mᵢ` | `→ 0` as t → ∞ |
| **bilevel LLM (ours)** | RCStrategy.decompose via LLM | RC_PLAYER worker via LLM | `→ 0` if LLM ≥ ε-greedy |
| **oracle** (lower bound) | `τ = e_{argmax M}` | `xᵢ = Mᵢ` | 0 |

For agent-side baselines (uniform / random / ε-greedy) we **bypass the worker
LLM** and just use the oracle agent (`xᵢ = Mᵢ`), so we isolate the
upper-level signal. To isolate the lower-level worker, we can ALSO swap the
LLM worker against an oracle in the bilevel run — but for the headline
comparison we use the full stack.

## Files

| Path | Action |
|------|--------|
| `scenarios/resource_contest/__init__.py` | Create |
| `scenarios/resource_contest/game.py` | Create — `GameParams`, `reward()`, `regret()`, `optimal_reward()`, `parse_action` |
| `scenarios/resource_contest/strategy.py` | Create — `RCStrategy(DecomposeStrategy)` |
| `scenarios/resource_contest/role.py` | Create — `RC_PLAYER` |
| `scenarios/resource_contest/tools.py` | Create — `commit_action` with soft reject |
| `scenarios/resource_contest/driver.py` | Create — `run_episode_with_llms`, `run_episode` |
| `scenarios/resource_contest/baselines.py` | Create — `uniform_policy`, `random_policy`, `eps_greedy_policy`, oracle agent |
| `scripts/rc_smoke.py` | Create — runs all methods × T rounds, prints regret table + JSON dump |
| `scenarios/gaussian_squeeze/` | Keep untouched for comparison |

## Default smoke params

```python
GameParams(n_agents=3, budget=1.0, max_actions=[3, 5, 8], x_max=10, T=15)
```

Optimal per-round reward: `1.0 · 8 = 8.0`. Optimal `G_15 = 0`.

Expected curves (qualitative):
- oracle: flat at reward=8
- ε-greedy: ramp from ~5 to ~8 in 3–5 rounds
- bilevel LLM: target equal-or-better than ε-greedy
- uniform: flat at `1.0 · mean(3,5,8) = 5.33`, so `G_T/T ≈ 2.67`
- random: same expectation as uniform, higher variance
