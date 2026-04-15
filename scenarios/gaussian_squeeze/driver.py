"""GS episode driver — runs T timesteps of the game.

Two entry points:
  - `run_episode_with_llms(...)` — fully parameterized, used in tests with FakeLLMs.
  - `run_episode(params, T)` — convenience wrapper that uses LiteLLM, used in smoke script.
"""
import re
import sys
from pathlib import Path
from typing import Callable

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import LLM, LiteLLM
from orchestrator.orchestrator import Orchestrator, Subtask
from worker.hooks import inject_workboard_on_start
from worker.react import ReactAgent
from worker.worker import Worker

from scenarios.gaussian_squeeze.game import GameParams, G, parse_action
from scenarios.gaussian_squeeze.role import GS_PLAYER
from scenarios.gaussian_squeeze.strategy import GSStrategy
from scenarios.gaussian_squeeze.tools import make_gs_toolset_for_agent


def run_episode_with_llms(
    params: GameParams,
    T: int,
    workspace: Path,
    orch_llm: LLM,
    make_worker_llm: Callable[[], LLM],
    log_filename: str = ".orchestrator-log.md",
    workboard_filename: str = ".workboard.md",
    scratch_prefix: str = ".agent-",
) -> list[dict]:
    """Run T timesteps. Returns a list of {t, actions, x, reward, tau} dicts."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    workboard = MarkdownMemory(workspace / workboard_filename)
    orch_log = MarkdownMemory(workspace / log_filename, persistent=True)
    scratches = [
        MarkdownMemory(workspace / f"{scratch_prefix}{i}.md", persistent=True)
        for i in range(params.n_agents)
    ]
    env = LocalEnv(root=workspace)

    def worker_factory(role, wb, sub: Subtask) -> Worker:
        i = sub.index
        gs_tools = make_gs_toolset_for_agent(env, workboard=wb, agent_id=i,
                                             lo=params.action_min, hi=params.action_max)

        def toolset(_env):
            return list(gs_tools)

        return Worker(
            agent=ReactAgent(
                llm=make_worker_llm(),
                max_steps=8,
                pre_step_hook=inject_workboard_on_start(wb),
            ),
            role=role,
            tools=toolset,
            env=env,
            workboard=wb,
            agent_memory=scratches[i],
        )

    strategy = GSStrategy(llm=orch_llm, params=params, log_memory=orch_log)
    orch = Orchestrator(
        llm=orch_llm,
        worker_factory=worker_factory,
        workboard=workboard,
        decompose_strategy=strategy,
        log_memory=None,  # we write a custom GS log entry below
        max_parallel=params.n_agents,
        role_registry={"gs_player": GS_PLAYER},
    )

    rows: list[dict] = []
    for t in range(T):
        aggregated = orch.run(f"timestep {t}")
        actions = _parse_actions_from_aggregated(
            aggregated, params.n_agents,
            lo=params.action_min, hi=params.action_max,
        )
        x = sum(actions)
        reward = G(x, params)
        tau = list(strategy.last_tau) if strategy.last_tau else [0.0] * params.n_agents
        orch_log.append(
            f"GS t={t}",
            f"x={x} reward={reward:.3f} tau={tau} actions={actions}",
        )
        rows.append({"t": t, "actions": actions, "x": x, "reward": reward, "tau": tau})

    return rows


def _parse_actions_from_aggregated(aggregated: str, n: int, lo: int, hi: int) -> list[int]:
    """Aggregated output is `### subtask 0\\n<final_answer>\\n\\n### subtask 1\\n...`.
    Each per-subtask block's final_answer is the agent's int as a string (per role prompt).
    """
    actions = [0] * n
    parts = re.split(r"### subtask (\d+)\n", aggregated)
    # parts is like ['', '0', '<body0>\n\n', '1', '<body1>\n\n', ...]
    for j in range(1, len(parts), 2):
        idx = int(parts[j])
        body = parts[j + 1] if j + 1 < len(parts) else ""
        a = parse_action(body, lo=lo, hi=hi)
        if 0 <= idx < n:
            if a is None:
                print(
                    f"warning: could not parse action from subtask {idx} body={body[:80]!r}",
                    file=sys.stderr,
                )
            else:
                actions[idx] = a
    return actions


def run_episode(
    params: GameParams,
    T: int,
    workspace: Path | str = "workspace/gs",
    trace_path: Path | str | None = None,
) -> list[dict]:
    """LiteLLM-backed convenience wrapper.

    If `trace_path` is provided (or the default `<workspace>/llm_trace.jsonl` is
    used), every LLM call is appended as a JSON line tagged with role
    (orchestrator / worker_<i>) for debugging.
    """
    workspace = Path(workspace)
    if trace_path is None:
        trace_path = workspace / "llm_trace.jsonl"
    trace_path = Path(trace_path)
    if trace_path.exists():
        trace_path.unlink()

    counter = {"n": 0}

    def _next_worker_llm():
        i = counter["n"] % params.n_agents
        counter["n"] += 1
        return LiteLLM(trace_path=trace_path, tag=f"worker_{i}")

    return run_episode_with_llms(
        params=params,
        T=T,
        workspace=workspace,
        orch_llm=LiteLLM(trace_path=trace_path, tag="orchestrator"),
        make_worker_llm=_next_worker_llm,
    )
