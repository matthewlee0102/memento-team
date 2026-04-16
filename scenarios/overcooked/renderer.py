"""Render GameState as text for LLM consumption."""
from __future__ import annotations

from scenarios.overcooked.common import Action, GameState


_DIR_ARROWS = {Action.RIGHT: "→", Action.DOWN: "↓", Action.LEFT: "←", Action.UP: "↑"}


def render_global(state: GameState) -> str:
    """Full kitchen state for orchestrator (~120 tokens)."""
    lines = [
        f"Kitchen {state.width}×{state.height}, step {state.step}/{state.max_steps}, "
        f"score {state.score}.",
        f"Recipe: {state.recipe}.",
    ]
    agents_parts = []
    for a in state.agents:
        arrow = _DIR_ARROWS.get(a.direction, "?")
        hold = a.holding if a.holding else "empty"
        agents_parts.append(f"A{a.agent_id}({a.pos.x},{a.pos.y}){arrow} {hold}")
    lines.append("Agents: " + " | ".join(agents_parts))

    pot_parts = []
    for i, p in enumerate(state.pots):
        if p.is_ready:
            status = "READY"
        elif p.is_cooking:
            status = f"cooking {p.cooking_timer}"
        elif p.ingredients > 0:
            status = f"[{p.ingredients} items] idle"
        else:
            status = "empty"
        pot_parts.append(f"P{i}({p.pos.x},{p.pos.y}) {status}")
    lines.append("Pots: " + " | ".join(pot_parts))

    if state.ingredient_positions:
        lines.append("Ingredients: " + " ".join(
            f"@({p.x},{p.y})" for p in state.ingredient_positions
        ))
    if state.plate_pile_positions:
        lines.append("Plates: " + " ".join(
            f"@({p.x},{p.y})" for p in state.plate_pile_positions
        ))
    if state.goal_positions:
        lines.append("Goal: " + " ".join(
            f"@({p.x},{p.y})" for p in state.goal_positions
        ))
    return "\n".join(lines)


def render_agent_view(state: GameState, agent_id: int) -> str:
    """Per-agent view for worker LLM (~80 tokens)."""
    a = state.agents[agent_id]
    arrow = _DIR_ARROWS.get(a.direction, "?")
    hold = a.holding if a.holding else "nothing"
    lines = [
        f"You are Agent {agent_id} at ({a.pos.x},{a.pos.y}) facing {arrow}, holding {hold}.",
    ]
    # Nearby objects
    nearby = []
    for i, p in enumerate(state.pots):
        if p.is_ready:
            nearby.append(f"pot_{i}({p.pos.x},{p.pos.y}) READY")
        elif p.is_cooking:
            nearby.append(f"pot_{i}({p.pos.x},{p.pos.y}) cooking {p.cooking_timer}")
        elif p.ingredients > 0:
            nearby.append(f"pot_{i}({p.pos.x},{p.pos.y}) [{p.ingredients} items]")
        else:
            nearby.append(f"pot_{i}({p.pos.x},{p.pos.y}) empty")
    for p in state.ingredient_positions:
        nearby.append(f"ingredient@({p.x},{p.y})")
    for p in state.plate_pile_positions:
        nearby.append(f"plates@({p.x},{p.y})")
    for p in state.goal_positions:
        nearby.append(f"goal@({p.x},{p.y})")
    for oa in state.agents:
        if oa.agent_id != agent_id:
            oa_hold = oa.holding if oa.holding else "empty"
            oa_arrow = _DIR_ARROWS.get(oa.direction, "?")
            nearby.append(f"Agent_{oa.agent_id}({oa.pos.x},{oa.pos.y}){oa_arrow} {oa_hold}")
    lines.append("Nearby: " + ", ".join(nearby))
    lines.append(f"Step {state.step}/{state.max_steps}, score {state.score}.")
    return "\n".join(lines)
