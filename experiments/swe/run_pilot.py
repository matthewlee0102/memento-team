"""SWE-bench Verified pilot runner.

Usage:
  uv run python -m experiments.swe.run_pilot --n 5
  uv run python -m experiments.swe.run_pilot --n 1 --model MiniMax-M2.7   # smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from scenarios.swe_bench.data import load_pilot_tasks
from scenarios.swe_bench.driver import run_episode

RESULTS_DIR = Path(__file__).parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--n-agents", type=int, default=2)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=1,
                    help="same-task re-attempts; m_o (orch_log) evolves across them")
    ap.add_argument("--task", type=str, default=None,
                    help="run only this instance_id")
    ap.add_argument("--model-name", type=str, default="memento-bilevel",
                    help="model_name_or_path written into the official predictions file")
    args = ap.parse_args()

    load_dotenv()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tasks = load_pilot_tasks(n=50 if args.task else args.n)
    if args.task:
        tasks = [t for t in tasks if t.instance_id == args.task]
        if not tasks:
            sys.exit(f"unknown task {args.task}")
        tasks = tasks[:1]

    summary = []
    for t in tasks:
        print(f"\n=== {t.instance_id} ({t.difficulty}) ===", file=sys.stderr)
        ws = Path("workspace/swe_pilot") / t.instance_id
        t0 = time.time()
        try:
            r = run_episode(t, workspace=ws, n_agents=args.n_agents,
                            max_rounds=args.max_rounds, n_episodes=args.episodes,
                            model=args.model)
        except Exception as e:  # noqa: BLE001
            import traceback
            r = {"instance_id": t.instance_id, "resolved": False,
                 "error": f"{type(e).__name__}: {e}",
                 "traceback": traceback.format_exc()[-2000:],
                 "elapsed_sec": time.time() - t0}
            print(f"[FAIL] {t.instance_id}: {e}", file=sys.stderr)
        out = RESULTS_DIR / f"{t.instance_id}.json"
        out.write_text(json.dumps(r, indent=2, default=str))
        jl = (r.get("j_history") or [{}])[-1]
        summary.append({
            "instance_id": t.instance_id,
            "J_last": jl.get("J"),
            "tests_ran": jl.get("tests_ran"),
            "diff_bytes": len((r.get("final_diff") or "")),
            "episodes": r.get("episodes_used"),
            "solved_by_J": r.get("solved_by_J"),
            "rounds": r.get("rounds_used"),
            "elapsed_sec": round(r.get("elapsed_sec", 0)),
            "error": r.get("error"),
        })
        print(f"  → {out}", file=sys.stderr)

    # Official-format predictions for `swebench.harness.run_evaluation`.
    # One JSON object per line: {instance_id, model_name_or_path, model_patch}.
    # The model_patch is our bilevel method's final diff for that instance.
    preds_path = RESULTS_DIR / "predictions.jsonl"
    with preds_path.open("w") as fh:
        for t, s in zip(tasks, summary):
            rj = json.loads((RESULTS_DIR / f"{t.instance_id}.json").read_text())
            fh.write(json.dumps({
                "instance_id": t.instance_id,
                "model_name_or_path": args.model_name,
                "model_patch": rj.get("final_diff") or "",
            }) + "\n")
    print(f"\n=== predictions → {preds_path} ===", file=sys.stderr)
    print("    eval these with the OFFICIAL harness (see SERVER_RUNBOOK.md §6):",
          file=sys.stderr)
    print(f"    python -m swebench.harness.run_evaluation -d princeton-nlp/SWE-bench_Verified "
          f"-s test -p {preds_path} --max_workers 2 --namespace none -id bilevel_eval",
          file=sys.stderr)

    n_diff = sum(1 for s in summary if s["diff_bytes"] > 0)
    print(f"\n=== PILOT DONE: {n_diff}/{len(summary)} produced a non-empty patch "
          f"(resolved = run official harness) ===", file=sys.stderr)
    (RESULTS_DIR / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(f"  {s['instance_id']}: J={s['J_last']} tests_ran={s['tests_ran']} "
              f"diff={s['diff_bytes']}B rounds={s['rounds']} {s['elapsed_sec']}s"
              + (f" ERROR={s['error']}" if s.get('error') else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
