"""GS episode driver — runs T timesteps of the game.

Two entry points:
  - `run_episode_with_llms(...)` — fully parameterized, used in tests with FakeLLMs.
  - `run_episode(params, T)` — convenience wrapper that uses LiteLLM, used in smoke script.
"""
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
    n_rounds: int = 1,
    log_filename: str = ".orchestrator-log.md",
    workboard_filename: str = ".workboard.md",
    scratch_prefix: str = ".agent-",
) -> list[dict]:
    """Run T timesteps, each with n_rounds rounds. Returns a list of per-timestep
    {t, actions, x, reward, tau} dicts where `actions` is the FINAL-round commit vector."""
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
        log_memory=None,  # we write custom GS log entries below
        max_parallel=params.n_agents,
        role_registry={"gs_player": GS_PLAYER},
    )

    rows: list[dict] = []
    for t in range(T):
        rounds = orch.run_rounds(f"timestep {t}", n_rounds=n_rounds)

        # Log each round's actions to orch_log for full trace.
        # The last round is authoritative for reward calculation.
        tau = list(strategy.last_tau) if strategy.last_tau else [0.0] * params.n_agents
        final_actions = _pairs_to_actions(
            rounds[-1], params.n_agents,
            lo=params.action_min, hi=params.action_max,
        )
        x = sum(final_actions)
        reward = G(x, params)

        for round_idx, pairs in enumerate(rounds):
            round_actions = _pairs_to_actions(
                pairs, params.n_agents,
                lo=params.action_min, hi=params.action_max,
            )
            round_x = sum(round_actions)
            round_reward = G(round_x, params)
            suffix = f" round={round_idx}" if n_rounds > 1 else ""
            orch_log.append(
                f"GS t={t}{suffix}",
                f"x={round_x} reward={round_reward:.3f} tau={tau} actions={round_actions}",
            )

        rows.append({"t": t, "actions": final_actions, "x": x, "reward": reward, "tau": tau})

    return rows


def _pairs_to_actions(pairs: list[tuple[int, str]], n: int, lo: int, hi: int) -> list[int]:
    """Convert Orchestrator.run_pairs() output to an ordered action vector.

    `pairs` is a sorted list of (subtask_index, final_answer_string). Each string
    is expected to contain the agent's integer action (per GS_PLAYER role prompt).
    `parse_action` tolerates whitespace / quotes / floats and clamps to [lo, hi].
    """
    actions = [0] * n
    for idx, body in pairs:
        if not (0 <= idx < n):
            continue
        a = parse_action(body, lo=lo, hi=hi)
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
    n_rounds: int = 1,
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

    worker_llms: dict[int, LiteLLM] = {}
    counter = {"n": 0}

    def _next_worker_llm() -> LiteLLM:
        i = counter["n"] % params.n_agents
        counter["n"] += 1
        if i not in worker_llms:
            worker_llms[i] = LiteLLM(trace_path=trace_path, tag=f"worker_{i}")
        return worker_llms[i]

    return run_episode_with_llms(
        params=params,
        T=T,
        workspace=workspace,
        orch_llm=LiteLLM(trace_path=trace_path, tag="orchestrator"),
        make_worker_llm=_next_worker_llm,
        n_rounds=n_rounds,
    )
