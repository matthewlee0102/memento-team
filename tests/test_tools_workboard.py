from pathlib import Path
from memory.markdown import MarkdownMemory
from worker.tools.workboard import make_workboard_tools


def test_read_and_edit_workboard(tmp_path: Path):
    mem = MarkdownMemory(tmp_path / "wb.md")
    tools = {t.name: t for t in make_workboard_tools(mem)}
    tools["edit_workboard"].call(section="Plan", content="step1")
    assert "step1" in tools["read_workboard"].call()
    tools["edit_workboard"].call(section="Plan", content="step1\nstep2")
    text = tools["read_workboard"].call()
    assert "step2" in text
