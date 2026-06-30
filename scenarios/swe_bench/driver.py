"""SWE-bench episode driver.

One episode = one SWE task, run per the canonical algorithm:

  Phase I   strategy LLM decomposes the issue (reads m_o + FULL m_e)
  Phase II  N workers act on the shared repo checkout, publishing reflections
            to the workboard. J is DENSE (test pass rate + judge), so writes
            are NOT strict-ascent-gated (RC Finding 1); J is logged per round.
  Phase III meta-reflection appended to orch_log; loop up to max_rounds or
            until J ≥ j_target.

Final evaluation (outside the loop, gold data): apply official test_patch and
run FAIL_TO_PASS → `resolved`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

from memory.markdown import MarkdownMemory
from orchestrator.llm import LLM, LiteLLM
from orchestrator.orchestrator import OrchContext, Subtask
from worker.hooks import inject_workboard_on_start
from worker.react import ReactAgent
from worker.worker import Worker

from scenarios.swe_bench.data import (
    SWETask, prepare_workspace, git_diff, reset_repo,
)
from scenarios.swe_bench.judge import compute_J, generate_tests, GEN_TEST_FILE
from scenarios.swe_bench.role import SWE_WORKER
from scenarios.swe_bench.strategy import SWEStrategy
from scenarios.swe_bench.tools import make_swe_tools


_REFLECT_PROMPT = """\
You are the orchestrator. A multi-agent attempt to fix this GitHub issue did NOT
succeed. Reflect so the NEXT attempt does better.

Issue:
{issue}

How you split it into worker jobs this attempt:
{decomposition}

Combined code diff the workers produced (may be empty):
```diff
{diff}
```

Automated verdict: J={J:.2f}, test_pass_rate={rate:.0%}, judge_score={score:.2f}
judge said: {reason}

Write a SHORT strategic lesson (≤5 sentences) for the next attempt: the likely
mistake, the specific code path / function to focus on, and how to decompose the
work differently. Be concrete and actionable. No preamble, no markdown headers.
"""


def _meta_reflect(orch_llm: LLM, issue: str, subtasks, diff: str, jr: dict,
                  log) -> str:
    """Phase III: sample a strategic reflection r_o to evolve m_o (orch_log)."""
    decomp = "\n".join(f"- agent {s.index}: {s.description}" for s in subtasks) or "(none)"
    try:
        resp = orch_llm.complete([{"role": "user", "content": _REFLECT_PROMPT.format(
            issue=issue[:4000], decomposition=decomp[:2000], diff=(diff or "(empty)")[:6000],
            J=jr.get("J", 0.0), rate=jr.get("test_pass_rate", 0.0),
            score=jr.get("judge_score", 0.0), reason=(jr.get("judge_reason") or "")[:300])}])
        return (resp.content or "").strip()[:1500]
    except Exception as e:  # noqa: BLE001
        log(f"[swe] meta-reflect failed: {e}")
        return ""


def run_episode_with_llms(
    task: SWETask,
    workspace: Path,
    orch_llm: LLM,
    make_worker_llm: Callable[[], LLM],
    n_agents: int = 2,
    max_rounds: int = 3,
    n_episodes: int = 1,
    j_target: float = 0.95,
    worker_max_steps: int = 28,
    log=lambda m: print(m, file=sys.stderr),
) -> dict:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    repo_name = task.repo.split("/")[-1]  # "psf/requests" -> "requests"
    repo_dir = prepare_workspace(task, workspace, log=log)
    workboard = MarkdownMemory(workspace / ".workboard.md")
    orch_log = MarkdownMemory(workspace / ".orchestrator-log.md", persistent=True)
    scratches = [MarkdownMemory(workspace / f".agent-{i}.md", persistent=True)
                 for i in range(n_agents)]
    # Fresh-run reset: m_o (orch_log) and per-agent scratch persist ACROSS EPISODES
    # within this call, but a NEW run on a reused workspace must start clean — else
    # a re-run inherits the previous run's lessons and results aren't reproducible.
    # (workboard is cleared per-episode below; the trace is unlinked by run_episode.)
    orch_log.overwrite("")
    for s in scratches:
        s.overwrite("")
    # Frozen-for-the-TASK generated tests (J's test component): generated once and
    # reused across every episode so J stays comparable across re-attempts.
    generate_tests(orch_llm, task.problem_statement, repo_dir, log=log, repo=repo_name)

    strategy = SWEStrategy(llm=orch_llm, n_agents=n_agents,
                           log_memory=orch_log, workboard=workboard,
                           max_rounds=max_rounds)
    strategy.issue = task.problem_statement

    episodes: list[dict] = []
    t0 = time.time()
    solved_by_J = False
    # The submitted patch is the HIGHEST-J diff produced across ALL rounds/episodes
    # — NOT the last one. Each episode resets the repo, so the repo's final state is
    # only the last attempt; an earlier episode may have produced a better fix.
    best_J = -1.0
    best_diff = ""

    # Slow-timescale k-loop: same task re-attempted; m_o (orch_log) evolves across
    # episodes, m_e (workboard) and the repo reset to ∅ at the start of each.
    for ep in range(n_episodes):
        if ep > 0:
            reset_repo(repo_dir)
        workboard.overwrite("")

        # Phase I — decompose ONCE per episode, reading m_o (orch_log carries prior
        # episodes' lessons) + FULL m_e.
        strategy.episode_idx = ep
        strategy.round_idx = 0
        strategy.j_summary = "n/a"
        subtasks = strategy.decompose(task.instance_id, OrchContext(task=task.instance_id))

        # Phase II — fast-timescale round loop on the shared checkout.
        j_history: list[dict] = []
        for rnd in range(max_rounds):
            # workers sequentially (shared files; avoids edit races)
            for sub in subtasks:
                i = sub.index
                tools = make_swe_tools(repo_dir, workboard, agent_id=i)
                worker = Worker(
                    agent=ReactAgent(
                        llm=make_worker_llm(),
                        max_steps=worker_max_steps,
                        pre_step_hook=inject_workboard_on_start(workboard),
                    ),
                    role=SWE_WORKER,
                    tools=lambda _env, _t=tools: list(_t),
                    env=None,
                    workboard=workboard,
                    agent_memory=scratches[i],
                )
                try:
                    worker.run(sub.description)
                except Exception as e:  # noqa: BLE001
                    log(f"[swe] ep{ep} worker_{i} crashed: {e}")

            # Dense J — measured, logged, NOT used to roll back writes (RC Finding 1).
            diff = git_diff(repo_dir)
            jr = compute_J(orch_llm, task.problem_statement, repo_dir, diff, log=log,
                           repo=repo_name)
            jr.update(episode=ep, round=rnd, diff_bytes=len(diff))
            j_history.append(jr)
            # Keep the best non-empty patch seen so far (ties → keep the earlier).
            if diff.strip() and jr["J"] > best_J:
                best_J, best_diff = jr["J"], diff
            log(f"[swe] {task.instance_id} ep{ep} round{rnd}: J={jr['J']:.3f} "
                f"(tests {jr['test_pass_rate']:.0%}, judge {jr['judge_score']:.2f}) "
                f"diff={len(diff)}B")
            if jr["J"] >= j_target:
                break

        last = j_history[-1] if j_history else {"J": 0.0, "test_pass_rate": 0.0,
                                                "judge_score": 0.0, "judge_reason": ""}
        diff = git_diff(repo_dir)
        solved_by_J = last["J"] >= j_target

        # Phase III — sample a strategic reflection r_o and evolve m_o (orch_log),
        # unless we've already hit the target or this is the final episode.
        reflection = ""
        if not solved_by_J and ep < n_episodes - 1:
            reflection = _meta_reflect(orch_llm, task.problem_statement, subtasks,
                                       diff, last, log=log)
            if reflection:
                orch_log.append(f"SWE {task.instance_id} ep{ep} lesson", reflection)
        orch_log.append(
            f"SWE {task.instance_id} ep{ep} result",
            f"J={last['J']:.3f} tests={last['test_pass_rate']:.2f} "
            f"judge={last['judge_score']:.2f} diff_bytes={len(diff)}",
        )
        episodes.append({"episode": ep, "j_history": j_history,
                         "J_last": last["J"], "diff_bytes": len(diff),
                         "reflection": reflection})
        if solved_by_J:
            log(f"[swe] J target reached in episode {ep}")
            break

    # Flatten the last episode's J history for the legacy return fields.
    j_history = episodes[-1]["j_history"] if episodes else []

    # The deliverable (model_patch) is the BEST-J patch across all rounds/episodes,
    # NOT the repo's final state (which is just the last attempt — earlier episodes
    # are reset away). `resolved` is intentionally NOT computed here: the in-repo
    # pytest path can't install per-task pinned deps and gave uninterpretable
    # verdicts. The authoritative `resolved` comes from the official
    # `swebench.harness.run_evaluation` fed `predictions.jsonl`.
    gen = repo_dir / GEN_TEST_FILE
    if gen.exists():
        gen.unlink()
    final_diff = best_diff  # highest-J patch seen; "" if no episode produced one
    elapsed = time.time() - t0
    log(f"[swe] {task.instance_id} FINAL: best_J={best_J if best_J >= 0 else 0:.3f} "
        f"patch={len(final_diff)}B elapsed={elapsed:.0f}s (resolved → official harness)")

    return {
        "instance_id": task.instance_id,
        "difficulty": task.difficulty,
        "resolved": None,  # filled by official swebench harness, not here
        "j_history": j_history,
        "episodes": episodes,
        "episodes_used": len(episodes),
        "solved_by_J": solved_by_J,
        "best_J": best_J if best_J >= 0 else 0.0,
        # FULL best-J diff — this becomes model_patch in predictions.jsonl; using the
        # highest-J patch (not the last) and never truncating (truncation would
        # corrupt the patch header and make `git apply` fail in the harness).
        "final_diff": final_diff,
        "rounds_used": len(j_history),
        "elapsed_sec": elapsed,
    }


def run_episode(task: SWETask, workspace: Path | str,
                n_agents: int = 2, max_rounds: int = 3, n_episodes: int = 1,
                model: str | None = None) -> dict:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    trace = workspace / "llm_trace.jsonl"
    if trace.exists():
        trace.unlink()

    cache: dict[int, LiteLLM] = {}
    counter = {"n": 0}

    def _worker_llm() -> LiteLLM:
        i = counter["n"] % n_agents
        counter["n"] += 1
        if i not in cache:
            cache[i] = LiteLLM(model=model, trace_path=trace, tag=f"worker_{i}")
        return cache[i]

    return run_episode_with_llms(
        task=task, workspace=workspace,
        orch_llm=LiteLLM(model=model, trace_path=trace, tag="orchestrator"),
        make_worker_llm=_worker_llm,
        n_agents=n_agents, max_rounds=max_rounds, n_episodes=n_episodes,
    )
