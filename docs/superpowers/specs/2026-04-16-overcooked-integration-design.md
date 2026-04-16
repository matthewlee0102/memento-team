# Overcooked V2 Integration — Design

**Date:** 2026-04-16
**Branch:** `game`
**Depends on:** milestones 1–4 (bilevel stack + hooks + retrieval)
**Status:** Design pending user review.

## Goal

Integrate JaxMARL's Overcooked V2 as the first *real* multi-agent coordination environment where workers have genuine strategic interaction — shared resources, spatial bottlenecks, task pipelines, and event-driven replanning. This proves the bilevel architecture on a problem where GS was too simple: workers actually need workboard, scratch, and multi-step reasoning.

## Design Decisions (locked)

| Decision | Choice |
|---|---|
| Action level | **Macro** — LLM outputs high-level commands ("go_to pot_0"), PathPlanner converts to low-level navigation |
| Environment | **Real JAX** — `jaxmarl` dependency, real Overcooked physics |
| Replan trigger | **Event-driven** — on delivery completed OR agent stuck (position unchanged for N steps) |
| Worker planning | **Simultaneous** — both workers plan from same state snapshot, zip-execute, collisions handled by game physics |

## Architecture

### Episode loop

```
Episode (400 game steps)
├── Orchestrator initial plan (1 LLM call)
│     "A0: ingredient gatherer (onion → pot), A1: plater-deliverer (plate → pot → goal)"
│
├── Macro-round loop:
│   ├── state_snapshot = adapter.render_text()
│   ├── Worker 0 + Worker 1 plan simultaneously (2 LLM calls, parallel)
│   │     W0: {"thought": "pot needs onion", "action": {"tool": "do_plan", "args": {"cmd": "pickup ingredient_0"}}}
│   │     W1: {"thought": "pot almost done", "action": {"tool": "do_plan", "args": {"cmd": "wait_near pot_0"}}}
│   ├── PathPlanner converts to action sequences
│   ├── Driver zips + steps env (5-10 game steps per macro round)
│   ├── Check events:
│   │     delivery? → orchestrator replan
│   │     stuck? (position unchanged for stuck_threshold steps) → orchestrator replan
│   └── Loop until episode done (step 400)
│
└── Return: total score (deliveries × 20)
```

### Macro action vocabulary

Workers output one of these as the `cmd` argument to `do_plan`:

| Command | Meaning | PathPlanner behavior |
|---|---|---|
| `pickup <target>` | Go to target and interact | Navigate to adjacent cell, face target, INTERACT |
| `place_in <target>` | Place held item into target | Navigate to pot/counter, face it, INTERACT |
| `deliver` | Go to goal and interact | Navigate to goal, INTERACT |
| `wait_near <target>` | Go near target, then STAY | Navigate to adjacent cell, then STAY ×N |
| `go_to <x> <y>` | Raw navigation | Navigate to cell |

`<target>` is one of: `ingredient_0`, `ingredient_1`, `pot_0`, `pot_1`, `plate_pile`, `goal`.
PathPlanner resolves target names to grid coordinates from current state.

### State → text rendering

**Global view (for orchestrator, ~120 tokens):**
```
Kitchen cramped_room 5×4, step 42/400, score 40 (2 deliveries).
Recipe: [onion, onion, onion].
Agents: A0(1,1)↓ empty | A1(1,2)→ holding plate
Pots: P0(3,1) [onion×1] idle | P1(3,2) [onion×3] cooking 12/20
Piles: onion@(2,1) onion@(2,2) plate@(3,3)
Goal: @(3,2)
```

**Per-agent view (for worker, ~80 tokens):**
```
You are Agent 0 at (1,1) facing ↓, holding nothing.
Nearby: onion_pile(2,1) pot_0(3,1)[onion×1,idle] Agent_1(1,2)→plate wall(0,1)
Your task: "gather onions and place in pots"
Step 42/400, score 40.
```

### Memory mapping

| Tier | Content in Overcooked |
|---|---|
| **orch_log** | Per-replan records: `{step, score, assignments, replan_reason, state_summary}` |
| **workboard** | Current assignments + per-agent progress: `## agent_0\ntask: gather onions\nstatus: holding onion, heading to pot_0` |
| **agent_scratch[i]** | Agent's tactical notes: "pot_0 is usually free", "Agent_1 blocks hallway at step ~50" |

### Stuck detection

```python
@dataclass
class StuckDetector:
    threshold: int = 10  # game steps without position change
    
    def check(self, agent_id: int, position_history: list[tuple]) -> bool:
        if len(position_history) < self.threshold:
            return False
        return len(set(position_history[-self.threshold:])) == 1
```

### Orchestrator strategy

```python
class OvercookedStrategy(DecomposeStrategy):
    """Reads state summary + orch_log, outputs role assignments per agent."""
    
    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]:
        # task = state summary text
        # LLM reasons about: what needs doing, who should do what
        # Returns N Subtasks with role descriptions
```

The orchestrator's prompt includes:
- Current kitchen state (global view)
- Recipe requirements
- What happened since last plan (deliveries, stuck events)
- Suggested role templates: gatherer, cook-monitor, plater, deliverer

### Worker tools

```python
def make_overcooked_tools(adapter, agent_id, planner) -> list[Tool]:
    observe()        → adapter.render_agent_view(agent_id)
    do_plan(cmd)     → planner.execute(agent_id, cmd) → returns observation after execution
    get_status()     → score, step, pot states, recipe
```

Workers also get `read_workboard`, `edit_workboard`, `read_scratch`, `write_scratch` (framework-injected as before).

## Token budget

| Component | Calls per episode | Tokens per call | Total |
|---|---|---|---|
| Orchestrator (initial + replans) | ~3-5 | ~500 | ~2K |
| Workers (macro rounds) | ~100-160 | ~300 | ~40K |
| **Total per episode** | | | **~42K** |

Comparable to GS T=10 smoke (~35K tokens).

## Dependencies

```toml
[dependency-groups]
overcooked = [
    "jaxmarl",
    "jax",
    "jaxlib",
]
```

Optional group — only installed when running Overcooked scenarios. Unit tests use a `MockAdapter` that simulates a tiny 3×3 grid without JAX.

## File structure

```
scenarios/overcooked/
  __init__.py
  config.py          # OvercookedConfig dataclass
  adapter.py         # OvercookedAdapter (wraps jaxmarl, stateful)
  renderer.py        # state → text (global + per-agent)
  planner.py         # MacroPlanner: cmd → action sequence via PathPlanner
  tools.py           # observe / do_plan / get_status
  strategy.py        # OvercookedStrategy (DecomposeStrategy)
  role.py            # COOK_WORKER Role
  driver.py          # run_episode with macro-round loop + event replan
  mock_adapter.py    # MockAdapter: tiny grid, no JAX dep, for unit tests

tests/
  test_oc_renderer.py
  test_oc_planner.py
  test_oc_tools.py
  test_oc_strategy.py
  test_oc_driver.py

scripts/
  oc_smoke.py        # Manual smoke: cramped_room, 2 agents, 400 steps
```

## Testing strategy

- `MockAdapter`: 3×3 grid, 1 ingredient pile, 1 pot, 1 goal, 2 agents. Deterministic. No JAX.
- All tests use `MockAdapter` + `FakeLLM`. Zero network, zero JAX.
- Real JAX env exercised only in `scripts/oc_smoke.py` (manual).
- `FakeLLM` scripts simulate: orchestrator returns assignments, workers return macro commands.

## Acceptance

1. All 84 existing tests pass unchanged.
2. ~10 new tests pass using MockAdapter + FakeLLM.
3. `scripts/oc_smoke.py` runs a 400-step episode with real LLM + real JAX Overcooked, completes at least 1 delivery, and produces llm_trace.jsonl + orch_log.
4. Streamlit viz can display Overcooked episodes (orch_log + trace).

## Non-Goals

- Beating RL baselines on Overcooked benchmarks.
- Supporting more than 2 agents (JaxMARL supports N, but we start with 2).
- Training/fine-tuning — this is inference-only (LLM agents zero-shot).
- Real-time visualization of game steps (post-episode replay only via Streamlit).
