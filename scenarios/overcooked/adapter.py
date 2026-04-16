"""Real Overcooked adapter wrapping JaxMARL's OvercookedV2.

Requires: uv sync --group overcooked (installs jax + jaxmarl).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxmarl.environments.overcooked_v2 import OvercookedV2
from jaxmarl.environments.overcooked_v2.common import StaticObject, DynamicObject

from scenarios.overcooked.common import (
    Action, AgentState, CellType, GameState, Position, PotState, StepEvents,
)
from scenarios.overcooked.config import OvercookedConfig
from scenarios.overcooked.planner import Planner


_STATIC_TO_CELL = {
    int(StaticObject.EMPTY): CellType.EMPTY,
    int(StaticObject.WALL): CellType.WALL,
    int(StaticObject.GOAL): CellType.GOAL,
    int(StaticObject.POT): CellType.POT,
    int(StaticObject.PLATE_PILE): CellType.PLATE_PILE,
}


class OvercookedAdapter:
    """Wraps JaxMARL OvercookedV2 into the GameState interface used by renderer/planner/tools."""

    def __init__(self, config: OvercookedConfig):
        self.config = config
        self._env = OvercookedV2(layout=config.layout, max_steps=config.max_steps)
        self._key = jax.random.PRNGKey(0)
        self._state = None
        self._prev_score = 0
        self._position_history: dict[int, list[Position]] = {}

    def reset(self) -> GameState:
        self._key, subkey = jax.random.split(self._key)
        obs, self._state = self._env.reset(subkey)
        self._prev_score = 0
        self._position_history = {i: [] for i in range(self.config.n_agents)}
        return self._to_game_state()

    def step(self, actions: dict[int, int]) -> tuple[GameState, StepEvents]:
        self._key, subkey = jax.random.split(self._key)
        jax_actions = {
            f"agent_{i}": jnp.int32(a) for i, a in actions.items()
        }
        obs, self._state, rewards, dones, info = self._env.step_env(
            subkey, self._state, jax_actions,
        )

        events = StepEvents()
        total_reward = sum(float(r) for r in rewards.values())
        if total_reward > 0:
            events.delivery = True
            events.score_delta = total_reward

        # Track positions for stuck detection
        for i in range(self.config.n_agents):
            pos = self._get_agent_pos(i)
            self._position_history[i].append(pos)

        # Stuck detection
        for i in range(self.config.n_agents):
            hist = self._position_history[i]
            if len(hist) >= self.config.stuck_threshold:
                recent = hist[-self.config.stuck_threshold:]
                if len(set((p.x, p.y) for p in recent)) == 1:
                    events.stuck_agents.append(i)

        return self._to_game_state(), events

    def get_state(self) -> GameState:
        return self._to_game_state()

    def _get_agent_pos(self, agent_id: int) -> Position:
        pos = self._state.agents.pos
        x = int(pos.x[agent_id]) if hasattr(pos.x, '__getitem__') else int(pos.x)
        y = int(pos.y[agent_id]) if hasattr(pos.y, '__getitem__') else int(pos.y)
        return Position(x, y)

    def _to_game_state(self) -> GameState:
        """Convert JAX state to our adapter-agnostic GameState."""
        grid_jax = self._state.grid
        w = grid_jax.shape[0]
        h = grid_jax.shape[1]

        # Static grid
        static = grid_jax[:, :, 0]
        grid = []
        for y in range(h):
            row = []
            for x in range(w):
                val = int(static[x, y])
                cell = _STATIC_TO_CELL.get(val, CellType.EMPTY)
                if val >= int(StaticObject.INGREDIENT_PILE_BASE):
                    cell = CellType.INGREDIENT_PILE
                row.append(cell)
            grid.append(row)

        # Agents
        agents = []
        for i in range(self.config.n_agents):
            pos = self._get_agent_pos(i)
            dir_val = int(self._state.agents.dir[i]) if hasattr(self._state.agents.dir, '__getitem__') else 0
            inv = self._state.agents.inventory
            inv_val = int(inv[i]) if hasattr(inv, '__getitem__') else int(inv)
            holding = ""
            if inv_val & int(DynamicObject.PLATE):
                holding = "plate"
            if inv_val & int(DynamicObject.COOKED):
                holding = "dish"
            if inv_val >= int(DynamicObject.BASE_INGREDIENT):
                holding = "ingredient_0"
            agents.append(AgentState(agent_id=i, pos=pos, direction=Action.DOWN, holding=holding))

        # Pots
        pots = []
        ingredient_positions = []
        plate_positions = []
        goal_positions = []
        for y in range(h):
            for x in range(w):
                val = int(static[x, y])
                if val == int(StaticObject.POT):
                    dynamic = int(grid_jax[x, y, 1])
                    extra = int(grid_jax[x, y, 2])
                    n_ing = bin(dynamic >> 2).count('1') if dynamic > 0 else 0
                    cooked = bool(dynamic & int(DynamicObject.COOKED))
                    timer = extra if extra > 0 and not cooked else (-1 if not cooked else 0)
                    pots.append(PotState(Position(x, y), n_ing, timer, cooked))
                elif val >= int(StaticObject.INGREDIENT_PILE_BASE):
                    ingredient_positions.append(Position(x, y))
                elif val == int(StaticObject.PLATE_PILE):
                    plate_positions.append(Position(x, y))
                elif val == int(StaticObject.GOAL):
                    goal_positions.append(Position(x, y))

        score = int(self._state.time) * 0  # compute from reward accumulation
        # Actually track score via events in step(); use a running total
        # For now, approximate from state — jaxmarl doesn't store cumulative score in state
        # We'll track it externally in the driver. Set to 0 here.

        return GameState(
            width=w, height=h, grid=grid, agents=agents, pots=pots,
            recipe=[0] * self.config.recipe_size,
            score=0,  # tracked externally by driver
            step=int(self._state.time),
            max_steps=self.config.max_steps,
            done=bool(self._state.terminal),
            ingredient_positions=ingredient_positions,
            plate_pile_positions=plate_positions,
            goal_positions=goal_positions,
        )


class JaxPlanner:
    """Planner that uses the same BFS approach as MockPlanner but reads from
    the real adapter's GameState. Delegates to MockPlanner's logic."""

    def __init__(self, adapter: OvercookedAdapter):
        self._adapter = adapter
        # Reuse MockPlanner logic — it only needs get_state()
        from scenarios.overcooked.planner import MockPlanner
        self._inner = MockPlanner(adapter)

    def plan(self, agent_id: int, cmd: str) -> list[int]:
        return self._inner.plan(agent_id, cmd)
