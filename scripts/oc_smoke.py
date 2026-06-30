"""Manual smoke test for Overcooked (milestone 5).

Runs one 400-step episode with 2 agents on cramped_room layout.
Falls back to MockAdapter if jaxmarl is not installed.

Prerequisites:
  LLM_MODEL and OPENAI_API_KEY set in .env.
  Optional: uv sync --group overcooked (for real JAX env).
"""
from pathlib import Path

from dotenv import load_dotenv

from scenarios.overcooked.config import OvercookedConfig
from scenarios.overcooked.driver import run_episode


def main() -> None:
    load_dotenv()
    config = OvercookedConfig(
        layout="cramped_room",
        max_steps=400,  # 长一点：希望看到 ≥2 次 delivery + workboard 门控双路径
        n_agents=2,
        cook_time=20,
        recipe_size=3,
        stuck_threshold=10,
    )
    workspace = Path("workspace/overcooked").resolve()
    result = run_episode(
        config=config, workspace=workspace,
        reset_orch_log=True, reset_scratches=True,  # clean per-run output for smoke
    )
    print("=" * 60)
    print(f"Score: {result['score']}")
    print(f"Steps: {result['steps']}")
    print(f"Deliveries: {result['deliveries']}")
    print(f"Replans: {result['replans']}")
    print("=" * 60)
    trace_path = workspace / "llm_trace.jsonl"
    n_calls = sum(1 for _ in trace_path.open(encoding="utf-8")) if trace_path.exists() else 0
    print(f"orch_log:   {workspace / '.orchestrator-log.md'}")
    print(f"llm_trace:  {trace_path}  ({n_calls} calls)")
    print(f"scratches:  {sorted(workspace.glob('.agent-*.md'))}")


if __name__ == "__main__":
    main()
