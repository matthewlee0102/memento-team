from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.hooks import (
    StepInfo,
    inject_workboard_on_start,
    inject_workboard_every_step,
    record_step_to_scratch,
    safe_call_pre_hook,
    safe_call_post_hook,
)


def _msgs():
    return [
        {"role": "system", "content": "you are an agent"},
        {"role": "user", "content": "Task: do thing"},
    ]


def test_inject_workboard_on_start_only_step_zero(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "5")
    hook = inject_workboard_on_start(wb)

    msgs = hook(_msgs(), StepInfo(step_idx=0))
    assert "Current workboard" in msgs[0]["content"]
    assert "agent_0" in msgs[0]["content"]

    msgs2 = hook(_msgs(), StepInfo(step_idx=1))
    assert "Current workboard" not in msgs2[0]["content"]


def test_inject_workboard_every_step(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "5")
    hook = inject_workboard_every_step(wb)

    msgs0 = hook(_msgs(), StepInfo(step_idx=0))
    msgs5 = hook(_msgs(), StepInfo(step_idx=5))
    assert "Current workboard" in msgs0[0]["content"]
    assert "Current workboard" in msgs5[0]["content"]


def test_record_step_to_scratch_appends_one_line(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "scratch.md", persistent=True)
    hook = record_step_to_scratch(sc)

    info = StepInfo(
        step_idx=2,
        raw_response='{"thought":"t","action":{"tool":"x","args":{}}}',
        parsed_action={"tool": "x", "args": {}},
        observation="ok",
    )
    hook(info)
    assert "step 2" in sc.read()
    assert "tool=x" in sc.read()


def test_safe_call_pre_hook_swallows_exceptions(tmp_path: Path):
    def bad_hook(messages, info):
        raise RuntimeError("boom")

    msgs = _msgs()
    out = safe_call_pre_hook(bad_hook, msgs, StepInfo(step_idx=0))
    assert out == msgs


def test_safe_call_post_hook_swallows_exceptions():
    def bad_hook(info):
        raise RuntimeError("boom")

    safe_call_post_hook(bad_hook, StepInfo(step_idx=0))
