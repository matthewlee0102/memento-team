import json

from orchestrator.llm import FakeLLM
from worker.base import AgentContext
from worker.hooks import StepInfo
from worker.react import ReactAgent
from worker.tool import Tool


def _echo_tool():
    return Tool(
        name="echo",
        description="echo",
        input_schema={"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
        func=lambda msg: f"got:{msg}",
    )


def test_pre_step_hook_modifies_messages():
    captured: list[int] = []

    def hook(messages, info):
        captured.append(info.step_idx)
        out = [dict(m) for m in messages]
        out[0]["content"] += " [HOOKED]"
        return out

    llm = FakeLLM([json.dumps({"thought": "t", "final": "done"})])
    agent = ReactAgent(llm=llm, max_steps=2, pre_step_hook=hook)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert captured == [0]
    assert "[HOOKED]" in llm.calls[0][0]["content"]


def test_post_step_hook_receives_populated_step_info():
    seen: list[StepInfo] = []

    def hook(info: StepInfo) -> None:
        seen.append(info)

    llm = FakeLLM([
        json.dumps({"thought": "t", "action": {"tool": "echo", "args": {"msg": "hi"}}}),
        json.dumps({"thought": "t", "final": "ok"}),
    ])
    agent = ReactAgent(llm=llm, max_steps=3, post_step_hook=hook)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    agent.run("task", [_echo_tool()], ctx)

    assert len(seen) == 2
    assert seen[0].step_idx == 0
    assert seen[0].parsed_action == {"tool": "echo", "args": {"msg": "hi"}}
    assert seen[0].observation is not None
    assert "got:hi" in seen[0].observation
    assert seen[1].step_idx == 1
    assert seen[1].parsed_action is None  # final-only step


def test_pre_step_hook_exception_does_not_crash():
    def bad(messages, info):
        raise RuntimeError("boom")

    llm = FakeLLM([json.dumps({"thought": "t", "final": "ok"})])
    agent = ReactAgent(llm=llm, max_steps=2, pre_step_hook=bad)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "ok"


def test_post_step_hook_exception_does_not_crash():
    def bad(info):
        raise RuntimeError("boom")

    llm = FakeLLM([json.dumps({"thought": "t", "final": "ok"})])
    agent = ReactAgent(llm=llm, max_steps=2, post_step_hook=bad)
    ctx = AgentContext(role_name="r", system_prompt="sys")
    result = agent.run("task", [_echo_tool()], ctx)
    assert result.final_answer == "ok"
