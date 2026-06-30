"""Build the OC ground-truth V-table for a layout and save it as a pkl.

The pkl format matches `OriginalAdapter.load_ground_truth_table()`: a dict
with at least a "V" key mapping state_key → min_steps_to_next_delivery.

Usage:
  uv run python scripts/build_oc_gt.py --layout asymmetric_advantages
  uv run python scripts/build_oc_gt.py --layout centre_pots --max-states 40000000

Memory note: each state ≈ 1-2 KB; 25M states ≈ 25-50 GB worst case in pure
Python dicts, which will NOT fit. We therefore default max_states to 20M and
accept "budget" truncation — V entries near the start state are still exact
as long as the truncation happens beyond the relevant frontier. The result
dict records reason: "complete" | "budget" so downstream knows.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

# repo root on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.oc.configs import get_config  # noqa: E402
from scenarios.overcooked.ground_truth import build_ground_truth  # noqa: E402
from scenarios.overcooked.original_adapter import OriginalAdapter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True,
                    help="config name in experiments/oc/configs.py (= layout name)")
    ap.add_argument("--max-states", type=int, default=20_000_000)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parents[1]
                    / "experiments" / "oc" / "ground_truth")
    args = ap.parse_args()

    cfg = get_config(args.layout)
    adapter = OriginalAdapter(cfg.config)
    adapter.reset()

    print(f"[build_oc_gt] layout={args.layout} n_agents={cfg.config.n_agents} "
          f"max_states={args.max_states:,}", file=sys.stderr)
    t0 = time.time()

    result = build_ground_truth(
        start_state=adapter._env.state,
        mdp=adapter._mdp,
        n_agents=cfg.config.n_agents,
        max_states=args.max_states,
        log=lambda m: print(f"[build_oc_gt] {m}", file=sys.stderr),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.layout}.pkl"
    with open(out, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

    from scenarios.overcooked.ground_truth import state_key
    v_start = result["V"].get(state_key(adapter._env.state))
    print(
        f"[build_oc_gt] DONE in {time.time()-t0:.0f}s — reason={result['reason']} "
        f"|states|={result['reachable_count']:,} |V|={len(result['V']):,} "
        f"V(s_start)={v_start} → {out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
