from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.scratch import make_scratch_tools


def test_scratch_tools_roundtrip(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "s.md", persistent=True)
    tools = {t.name: t for t in make_scratch_tools(sc)}
    assert set(tools) == {"read_scratch", "write_scratch"}

    tools["write_scratch"].call(content="my self model: I overshoot by +1")
    assert "overshoot" in tools["read_scratch"].call()

    tools["write_scratch"].call(content="updated: I undershoot by -0.5")
    text = tools["read_scratch"].call()
    assert "undershoot" in text
    assert "overshoot" not in text


def test_scratch_persists_across_two_makes(tmp_path: Path):
    """Scratch is per-agent persistent. A new tool factory pointed at the same
    MemoryPort must see prior writes."""
    sc = MarkdownMemory(tmp_path / "s.md", persistent=True)
    t1 = {t.name: t for t in make_scratch_tools(sc)}
    t1["write_scratch"].call(content="memory from t=0")

    t2 = {t.name: t for t in make_scratch_tools(sc)}
    assert "memory from t=0" in t2["read_scratch"].call()
