"""Overcooked-specific worker tools: observe, do_plan, get_status."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from worker.tool import Tool
from scenarios.overcooked.renderer import render_agent_view, render_global, log_game_state


def _find_retreat_action(adapter, agent_id: int):
    """After placing in pot, find a direction to step away so we don't block the pot cell."""
    from scenarios.overcooked.common import Action, DIRECTION_DELTAS, CellType
    state = adapter.get_state()
    a = state.agents[agent_id]
    # Try each direction; pick the first one that leads to an EMPTY cell
    for action in [Action.DOWN, Action.RIGHT, Action.LEFT, Action.UP]:
        dx, dy = DIRECTION_DELTAS[action]
        nx, ny = a.pos.x + dx, a.pos.y + dy
        if 0 <= ny < state.height and 0 <= nx < state.width:
            if state.grid[ny][nx] in (CellType.EMPTY, CellType.GOAL):
                # Don't retreat into another agent
                occupied = {(o.pos.x, o.pos.y) for o in state.agents if o.agent_id != agent_id}
                if (nx, ny) not in occupied:
                    return int(action)
    return None


def make_overcooked_tools(
    adapter, agent_id: int, planner,
    game_log_path: Path | None = None,
) -> list[Tool]:
    """Create tools for one worker in the Overcooked scenario.

    - observe(): returns the agent's local view as text
    - do_plan(cmd): executes a macro command (e.g., "pickup ingredient_0") via planner,
      steps the env, returns the new observation
    - get_status(): returns score, step, pot states as a readable string
    """

    def _observe() -> str:
        state = adapter.get_state()
        return render_agent_view(state, agent_id)

    def _do_plan(cmd: str) -> str:
        """Execute a macro command. The planner converts it to a sequence of low-level
        actions. The adapter steps once per action, with the other agents doing STAY.
        After place_in commands, auto-steps away from the pot so the agent doesn't block.
        Returns the observation after all actions are executed."""
        from scenarios.overcooked.common import Action, DIRECTION_DELTAS, CellType
        action_seq = planner.plan(agent_id, cmd)

        # After placing something, auto-retreat: step backward to free the pot-adjacent cell
        if cmd.strip().startswith("place_in"):
            retreat = _find_retreat_action(adapter, agent_id)
            if retreat is not None:
                action_seq.append(retreat)

        n_agents = adapter.config.n_agents
        last_events = None
        for action_int in action_seq:
            actions = {i: Action.STAY for i in range(n_agents)}
            actions[agent_id] = action_int
            _, last_events = adapter.step(actions)
            # Log every game step for per-step replay
            if game_log_path is not None:
                _st = adapter.get_state()
                ev = ""
                if last_events and last_events.delivery:
                    ev = "delivery!"
                log_game_state(game_log_path, _st, event=ev,
                               worker_actions={str(agent_id): cmd})
            if adapter.get_state().done:
                break
        state = adapter.get_state()
        obs = render_agent_view(state, agent_id)
        event_notes = []
        if last_events and last_events.delivery:
            event_notes.append(f"Delivery! +{last_events.score_delta}")
        if last_events and last_events.stuck_agents:
            event_notes.append(f"Stuck agents: {last_events.stuck_agents}")
        if event_notes:
            obs += "\nEvents: " + "; ".join(event_notes)
        return obs

    def _get_status() -> str:
        state = adapter.get_state()
        return render_global(state)

    return [
        Tool(
            name="observe",
            description="Get your current view of the kitchen.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            func=_observe,
        ),
        Tool(
            name="do_plan",
            description=(
                "Execute a macro command. Valid commands:\n"
                "  pickup <target> — go to target and pick it up (ingredient_0, plate_pile)\n"
                "  place_in <target> — place held item into target (pot_0, pot_1)\n"
                "  deliver — go to goal and deliver held dish\n"
                "  wait_near <target> — go near target then wait\n"
                "After execution, returns your updated view."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Macro command string."},
                },
                "required": ["cmd"],
                "additionalProperties": False,
            },
            func=_do_plan,
        ),
        Tool(
            name="get_status",
            description="Get full kitchen status: score, step, all pot states, recipe.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            func=_get_status,
        ),
    ]
