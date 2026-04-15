"""Manual smoke test for Gaussian Squeeze (milestone 2).

Runs T=3 timesteps with N=3 agents against the real LLM (via .env config).
Prints per-timestep results and confirms orch_log was written.

Prerequisites:
  OPENAI_API_KEY (or OPENROUTER_API_KEY) and LLM_MODEL set in .env.
"""
from pathlib import Path

from dotenv import load_dotenv

from scenarios.gaussian_squeeze.driver import run_episode
from scenarios.gaussian_squeeze.game import GameParams

# Multi-round dispatch hyper-parameter. Set to 1 for the single-round baseline
# (milestone 2 behavior). Set to 2-3 to see whether in-timestep negotiation
# changes convergence on GS (spoiler: GS rarely benefits since the orchestrator
# already solves the allocation — this is for infrastructure validation).
N_ROUNDS = 1


def main() -> None:
    load_dotenv()
    params = GameParams(mu=15.0, sigma=4.0, n_agents=3)
    workspace = Path("workspace/gs").resolve()
    rows = run_episode(params=params, T=10, workspace=workspace, n_rounds=N_ROUNDS)
    print("=" * 60)
    for r in rows:
        print(f"t={r['t']}  actions={r['actions']}  x={r['x']}  reward={r['reward']:.3f}  τ={r['tau']}")
    print("=" * 60)
    trace_path = workspace / "llm_trace.jsonl"
    n_calls = sum(1 for _ in trace_path.open(encoding="utf-8")) if trace_path.exists() else 0
    print(f"orch_log:   {workspace / '.orchestrator-log.md'}")
    print(f"llm_trace:  {trace_path}  ({n_calls} calls)")
    print(f"scratches:  {sorted(workspace.glob('.agent-*.md'))}")


if __name__ == "__main__":
    main()
