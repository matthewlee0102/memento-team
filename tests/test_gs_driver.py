import json
from pathlib import Path

from orchestrator.llm import FakeLLM
from scenarios.gaussian_squeeze.driver import run_episode_with_llms
from scenarios.gaussian_squeeze.game import GameParams


def test_driver_two_timesteps_two_agents(tmp_path: Path):
    """End-to-end with FakeLLMs: 2 agents, 2 timesteps. Verify orch_log entries
    and that final actions are recoverable."""
    params = GameParams(mu=10.0, sigma=3.0, n_agents=2)

    orch_scripts = [
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
    ]
    orch_llm = FakeLLM(orch_scripts)

    def worker_script(action: int) -> list[str]:
        return [
            json.dumps({"thought": "commit", "action": {"tool": "commit_action", "args": {"action": action}}}),
            json.dumps({"thought": "final", "final": str(action)}),
        ]

    worker_scripts = [worker_script(5), worker_script(5), worker_script(5), worker_script(5)]
    worker_llm_factory = iter(worker_scripts)

    rows = run_episode_with_llms(
        params=params,
        T=2,
        workspace=tmp_path,
        orch_llm=orch_llm,
        make_worker_llm=lambda: FakeLLM(next(worker_llm_factory)),
    )
    assert len(rows) == 2
    assert rows[0]["actions"] == [5, 5]
    assert rows[0]["x"] == 10
    assert rows[1]["actions"] == [5, 5]
    log = (tmp_path / ".orchestrator-log.md").read_text(encoding="utf-8")
    assert "GS t=0" in log
    assert "GS t=1" in log


def test_driver_log_entries_parse_back_via_history(tmp_path: Path):
    """Verify driver-emitted orch_log entries are recoverable by GSStrategy.History."""
    from memory.markdown import MarkdownMemory
    from scenarios.gaussian_squeeze.strategy import History

    params = GameParams(mu=10.0, sigma=3.0, n_agents=2)
    orch_llm = FakeLLM([
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
    ])

    def worker_script(action: int) -> list[str]:
        return [
            json.dumps({"thought": "commit", "action": {"tool": "commit_action", "args": {"action": action}}}),
            json.dumps({"thought": "final", "final": str(action)}),
        ]
    worker_scripts = [worker_script(4), worker_script(6)]
    it = iter(worker_scripts)

    run_episode_with_llms(
        params=params, T=1, workspace=tmp_path,
        orch_llm=orch_llm, make_worker_llm=lambda: FakeLLM(next(it)),
    )

    log_text = (tmp_path / ".orchestrator-log.md").read_text(encoding="utf-8")
    h = History.from_log(log_text, tail=5)
    assert len(h.records) == 1
    assert h.records[0]["actions"] == [4, 6]
    assert h.records[0]["x"] == 10
    assert h.records[0]["tau"] == [5.0, 5.0]


def test_driver_n_rounds_2_uses_final_round_for_reward(tmp_path: Path):
    """With n_rounds=2, the FINAL round's actions determine the reward,
    and orch_log should show 2 entries per timestep."""
    params = GameParams(mu=10.0, sigma=3.0, n_agents=2)
    orch_llm = FakeLLM([
        json.dumps({"mu_hat": 10.0, "tau": [5.0, 5.0], "reasoning": "even"}),
    ])

    # T=1, N=2, K=2 → 4 worker LLM scripts in order: r0/agent0, r0/agent1, r1/agent0, r1/agent1
    # Round 0: commit 3 (suboptimal — x=6)
    # Round 1: commit 5 (optimal — x=10, reward peak)
    def script(action: int) -> list[str]:
        return [
            json.dumps({"thought": "commit", "action": {"tool": "commit_action", "args": {"action": action}}}),
            json.dumps({"thought": "final", "final": str(action)}),
        ]

    scripts = [script(3), script(3), script(5), script(5)]
    it = iter(scripts)

    rows = run_episode_with_llms(
        params=params, T=1, workspace=tmp_path,
        orch_llm=orch_llm, make_worker_llm=lambda: FakeLLM(next(it)),
        n_rounds=2,
    )

    assert len(rows) == 1
    assert rows[0]["actions"] == [5, 5]  # final round
    assert rows[0]["x"] == 10

    log_text = (tmp_path / ".orchestrator-log.md").read_text(encoding="utf-8")
    assert log_text.count("## GS t=0 round=0") == 1
    assert log_text.count("## GS t=0 round=1") == 1
