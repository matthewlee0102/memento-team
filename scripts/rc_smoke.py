"""Resource Contest smoke + baseline comparison.

Runs the bilevel LLM stack alongside four reference baselines on the same
parameters, prints cumulative-regret curves and a summary table.

Methods:
  - oracle         : τ on argmax M  → regret 0 (lower bound)
  - eps_greedy     : explore 1 round then exploit, ε=0.1
  - uniform        : τᵢ = C/N every round
  - random         : Dirichlet(1ⁿ)
  - bilevel_llm    : RCStrategy + RC_PLAYER worker (the proposed method)

Pass `--no-llm` to skip the LLM run (useful for quick CI / sanity checks).
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from scenarios.resource_contest.baselines import (
    eps_greedy_policy, oracle_policy, random_policy, run_episode_with_policy,
    uniform_policy,
)
from scenarios.resource_contest.game import GameParams, optimal_reward


# ---- Params ----------------------------------------------------------------

PARAMS = GameParams(
    n_agents=3,
    max_actions=(3, 5, 8),
    budget=1.0,
    x_max=10,
)
T = 15
SEED = 42


def _cum(rows: list[dict], key: str) -> list[float]:
    out, total = [], 0.0
    for r in rows:
        total += r[key]
        out.append(total)
    return out


def _summarize(name: str, rows: list[dict]) -> dict:
    cum_regret = _cum(rows, "regret")
    cum_reward = _cum(rows, "reward")
    last3 = rows[-3:] if len(rows) >= 3 else rows
    simple_regret = sum(r["regret"] for r in last3) / len(last3)
    return {
        "method": name,
        "cum_regret": cum_regret[-1],
        "cum_reward": cum_reward[-1],
        "simple_regret_last3": simple_regret,
        "final_tau": [round(t, 3) for t in rows[-1]["tau"]],
        "final_reward": rows[-1]["reward"],
    }


def _print_curve(name: str, rows: list[dict]) -> None:
    print(f"\n--- {name} ---")
    print(" t |   tau                   |  x_eff       | reward | regret | cum_regret")
    cum = 0.0
    for r in rows:
        cum += r["regret"]
        tau_s = "[" + ", ".join(f"{x:.2f}" for x in r["tau"]) + "]"
        x_s = str(r["x_effective"])
        print(
            f" {r['t']:2d} | {tau_s:23s} | {x_s:12s} | "
            f"{r['reward']:6.3f} | {r['regret']:6.3f} | {cum:8.3f}"
        )


def _print_summary_table(summaries: list[dict]) -> None:
    print("\n" + "=" * 78)
    print(f"{'method':18s} | {'cum_regret':>10s} | {'cum_reward':>10s} | "
          f"{'simple_regret':>13s} | final τ")
    print("-" * 78)
    for s in summaries:
        print(
            f"{s['method']:18s} | {s['cum_regret']:>10.3f} | {s['cum_reward']:>10.3f} | "
            f"{s['simple_regret_last3']:>13.3f} | {s['final_tau']}"
        )
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the bilevel LLM run (run baselines only)")
    ap.add_argument("--T", type=int, default=T, help="rounds (default 15)")
    args = ap.parse_args()

    rounds = args.T
    R_star = optimal_reward(PARAMS)
    print(f"Resource Contest: N={PARAMS.n_agents}, M={PARAMS.max_actions}, "
          f"C={PARAMS.budget}, T={rounds}, R*={R_star:.3f}, seed={SEED}")

    results: dict[str, list[dict]] = {}

    # ---- baselines (no LLM) ----
    methods = [
        ("oracle", oracle_policy),
        ("eps_greedy_0.1", eps_greedy_policy(epsilon=0.1, explore_rounds=1)),
        ("uniform", uniform_policy),
        ("random", random_policy),
    ]
    for name, policy in methods:
        rows = run_episode_with_policy(PARAMS, T=rounds, policy=policy, seed=SEED)
        results[name] = rows
        _print_curve(name, rows)

    # ---- bilevel LLM ----
    if not args.no_llm:
        load_dotenv()
        try:
            from scenarios.resource_contest.driver import run_episode as run_llm
            workspace = Path("workspace/rc").resolve()
            rows = run_llm(params=PARAMS, T=rounds, workspace=workspace)
            results["bilevel_llm"] = rows
            _print_curve("bilevel_llm", rows)
        except Exception as e:
            print(f"\nbilevel_llm run FAILED ({type(e).__name__}: {e})", file=sys.stderr)
            print("Continuing with baselines only.", file=sys.stderr)

    # ---- summary ----
    summaries = [_summarize(name, rows) for name, rows in results.items()]
    _print_summary_table(summaries)

    # ---- dump ----
    out = Path("workspace/rc/comparison.json").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "params": {
            "n_agents": PARAMS.n_agents,
            "max_actions": list(PARAMS.max_actions),
            "budget": PARAMS.budget,
            "x_max": PARAMS.x_max,
            "T": rounds,
            "R_star": R_star,
        },
        "summaries": summaries,
        "rows": {k: v for k, v in results.items()},
    }, indent=2, default=str))
    print(f"\nresults dumped to {out}")


if __name__ == "__main__":
    main()
