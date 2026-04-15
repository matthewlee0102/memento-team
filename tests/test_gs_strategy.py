import json
from pathlib import Path

from memory.markdown import MarkdownMemory
from orchestrator.llm import FakeLLM
from orchestrator.orchestrator import OrchContext
from scenarios.gaussian_squeeze.game import GameParams
from scenarios.gaussian_squeeze.strategy import GSStrategy, History


def test_strategy_returns_n_subtasks(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM([
        json.dumps({"mu_hat": 25.0, "tau": [5.0, 5.0, 5.0, 5.0, 5.0], "reasoning": "even split"}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=25.0, sigma=5.0, n_agents=5), log_memory=log)
    subs = strat.decompose("timestep 0", OrchContext(task="t"))
    assert len(subs) == 5
    assert subs[0].role_name == "gs_player"
    assert "tau" in subs[0].description.lower() or "τ" in subs[0].description
    assert sorted(s.index for s in subs) == [0, 1, 2, 3, 4]


def test_strategy_clamps_tau_to_action_range(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM([
        json.dumps({"mu_hat": 50.0, "tau": [-3.0, 5.5, 12.0, 9.0, 0.0], "reasoning": "..."}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=50.0, sigma=5.0, n_agents=5), log_memory=log)
    subs = strat.decompose("t", OrchContext(task="t"))
    import re
    for s in subs:
        m = re.search(r"τ.*?=\s*(-?\d+(\.\d+)?)", s.description)
        assert m is not None, s.description
        val = float(m.group(1))
        assert 0.0 <= val <= 9.0, f"tau out of range: {val} in subtask {s.index}"


def test_strategy_handles_empty_log_with_default_prompt(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM([
        json.dumps({"mu_hat": 20.0, "tau": [4.0, 4.0, 4.0], "reasoning": "no history; uniform"}),
    ])
    strat = GSStrategy(llm=llm, params=GameParams(mu=20.0, sigma=4.0, n_agents=3), log_memory=log)
    subs = strat.decompose("t=0", OrchContext(task="t=0"))
    assert len(subs) == 3


def test_strategy_handles_nan_in_llm_output(tmp_path: Path):
    """LLM emits NaN values — strategy must replace with safe defaults, never produce NaN τ."""
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    # JSON spec doesn't allow NaN literally, but Python's json.dumps can produce 'NaN'
    # if allow_nan=True (default). Test with text that yields NaN after parse:
    raw = '{"mu_hat": NaN, "tau": [NaN, 5.0, Infinity], "reasoning": "broken"}'
    llm = FakeLLM([raw])
    strat = GSStrategy(llm=llm, params=GameParams(mu=15.0, sigma=4.0, n_agents=3), log_memory=log)
    subs = strat.decompose("t", OrchContext(task="t"))
    assert len(subs) == 3
    # last_tau values must all be finite floats in [0, 9]
    import math as _m
    for v in strat.last_tau:
        assert _m.isfinite(v)
        assert 0.0 <= v <= 9.0


def test_strategy_handles_unparseable_llm_output(tmp_path: Path):
    """LLM emits garbage — strategy must fall back to params.mu + even split, not raise."""
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    llm = FakeLLM(["this is not json at all"])
    strat = GSStrategy(llm=llm, params=GameParams(mu=21.0, sigma=5.0, n_agents=3), log_memory=log)
    subs = strat.decompose("t", OrchContext(task="t"))
    assert len(subs) == 3
    # Fallback: even split of params.mu = 21.0 / 3 = 7.0 each (within [0, 9])
    for v in strat.last_tau:
        assert abs(v - 7.0) < 1e-6


def test_history_parses_orch_log_entries(tmp_path: Path):
    log = MarkdownMemory(tmp_path / "log.md", persistent=True)
    log.append(
        "GS t=0",
        "x=23 reward=0.85 tau=[5.0, 5.0, 5.0, 5.0, 5.0] actions=[5, 4, 5, 4, 5]",
    )
    log.append(
        "GS t=1",
        "x=27 reward=0.91 tau=[5.5, 5.5, 5.5, 5.5, 5.5] actions=[6, 5, 6, 5, 5]",
    )
    h = History.from_log(log.read(), tail=5)
    assert len(h.records) == 2
    assert h.records[0]["x"] == 23
    assert h.records[1]["actions"] == [6, 5, 6, 5, 5]
    biases = h.bias_per_agent(n=5)
    # agent_0: ((5-5.0) + (6-5.5)) / 2 = 0.25
    assert abs(biases[0] - 0.25) < 1e-6
