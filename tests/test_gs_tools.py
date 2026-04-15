from pathlib import Path

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from scenarios.gaussian_squeeze.tools import make_gs_toolset_for_agent


def test_commit_action_writes_workboard(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_gs_toolset_for_agent(env, workboard=wb, agent_id=2)}
    out = tools["commit_action"].call(action=5)
    assert "5" in out
    assert "agent_2" in wb.read()
    assert "5" in wb.read()


def test_commit_action_clamps_out_of_range(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_gs_toolset_for_agent(env, workboard=wb, agent_id=0)}
    out = tools["commit_action"].call(action=15)
    assert "9" in out
    assert "warning" in out.lower() or "clamp" in out.lower()
