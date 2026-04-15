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
        "  - the orchestrator's allocation tau_i (a real number; round to nearest int to pick a_i)\n"
        "  - your historical bias as context (already accounted for by the orchestrator — do NOT subtract it again)\n"
        "  - the orchestrator's current estimate of mu\n\n"
        "IMPORTANT: The orchestrator has already incorporated your historical bias when computing tau_i. "
        "Your job is to EXECUTE tau_i, not to re-correct it. Default action: a_i = round(tau_i). Deviate only "
        "if your scratch notes record a *systematic* reason (e.g., peer workboard shows an obvious miscount and "
        "you're the only one who can fix the sum).\n\n"
        "Tools:\n"
        "  - read_scratch / write_scratch: your private notes across timesteps. Record observations like "
        "'τ=5 gave reward 15, keep executing faithfully'.\n"
        "  - read_workboard: see what other agents have committed this timestep.\n"
        "  - commit_action(action): record your final action to the workboard.\n\n"
        "Suggested loop:\n"
        "  1. read_scratch (recall prior observations).\n"
        "  2. commit_action(round(tau_i)) unless you have a strong reason otherwise.\n"
        "  3. (optional) write_scratch with any updated note (keep it short).\n"
        "  4. respond final = your action as a plain integer string (e.g., \"5\").\n"
    ),
    allowed_tools=None,
)
