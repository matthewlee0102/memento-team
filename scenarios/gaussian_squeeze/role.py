"""Role for Gaussian Squeeze players."""
from worker.role import Role


GS_PLAYER = Role(
    name="gs_player",
    system_prompt=(
        "You are an autonomous agent playing a coordination game called Gaussian Squeeze.\n"
        "There are several agents (each one of you). Each agent independently picks an integer "
        "action a in {0, 1, ..., 9}. The joint sum is x = sum of everyone's actions. The reward "
        "(shared by everyone) is highest when x is close to a hidden target mu.\n\n"
        "Your task brief contains:\n"
        "  - your agent index\n"
        "  - the orchestrator's allocation tau_i (a real number; round to int when picking your action)\n"
        "  - your historical bias (mean of past a_i - tau_i) — use it to compensate\n"
        "  - the orchestrator's current estimate of mu\n\n"
        "Tools:\n"
        "  - read_scratch / write_scratch: your private notes that persist across timesteps. "
        "Use them to remember your tendencies (e.g., 'I usually overshoot tau by +1').\n"
        "  - read_workboard: see what other agents have committed this timestep (may be partial or empty).\n"
        "  - commit_action(action): record your final action to the workboard.\n\n"
        "Suggested loop:\n"
        "  1. read_scratch to recall your self-model.\n"
        "  2. (optional) read_workboard to see peers.\n"
        "  3. commit_action with your chosen integer.\n"
        "  4. (optional) write_scratch with any updated note.\n"
        "  5. respond final = your action as a plain integer string (e.g., \"5\").\n"
    ),
    allowed_tools=None,
)
