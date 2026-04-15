"""GS-specific tools. The headline tool is `commit_action`, which writes the
agent's chosen action to the shared workboard (so peers can see it) and returns
a confirmation string. The worker is then expected to issue its `final` answer
as the action integer in plain string form."""
from env.base import Environment
from memory.base import MemoryPort
from worker.tool import Tool


def make_gs_toolset_for_agent(
    env: Environment, workboard: MemoryPort, agent_id: int, lo: int = 0, hi: int = 9
) -> list[Tool]:
    """Returns a list of GS-specific tools bound to a particular agent's identity.

    The agent_id closure is intentional — each Worker is built per-agent in
    Orchestrator's worker_factory, so the binding is well-scoped.
    """
    section = f"agent_{agent_id}"

    def _commit_action(action: int) -> str:
        clamped = max(lo, min(hi, int(action)))
        warning = ""
        if clamped != action:
            warning = f" (warning: clamped from {action} to {clamped})"
        workboard.edit(section, f"action={clamped}")
        return f"committed: agent_{agent_id} action={clamped}{warning}"

    return [
        Tool(
            name="commit_action",
            description=(
                f"Commit your chosen integer action in [{lo}, {hi}] to the shared "
                f"workboard. After calling this, respond with the same integer as your final answer."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "integer",
                        "description": f"Integer action in [{lo}, {hi}].",
                        "minimum": lo,
                        "maximum": hi,
                    }
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            func=_commit_action,
        )
    ]
