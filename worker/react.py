import json
from typing import Any

from orchestrator.llm import LLM
from worker.base import AgentContext, AgentResult
from worker.tool import Tool


_SYSTEM_TEMPLATE = """\
{role_prompt}

You have these tools:
{tool_list}

Each turn output EXACTLY ONE JSON object, no prose outside it.

To call a tool:
{{"thought": "short reasoning", "action": {{"tool": "<name>", "args": {{...}}}}}}

To finish:
{{"thought": "short reasoning", "final": "your answer"}}

Rules:
- Only one tool call per turn.
- Arguments must match the tool's input_schema.
- When you have enough information, respond with "final".
"""


def _format_tool_list(tools: list[Tool]) -> str:
    lines = []
    for t in tools:
        schema = json.dumps(t.input_schema, ensure_ascii=False)
        lines.append(f"- {t.name}: {t.description}\n  schema: {schema}")
    return "\n".join(lines)


def _safe_json_loads(text: str) -> tuple[Any, str | None]:
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"


class ReactAgent:
    def __init__(self, llm: LLM, max_steps: int = 20):
        self.llm = llm
        self.max_steps = max_steps

    def run(self, task: str, tools: list[Tool], ctx: AgentContext) -> AgentResult:
        tool_map = {t.name: t for t in tools}
        system = _SYSTEM_TEMPLATE.format(
            role_prompt=ctx.system_prompt,
            tool_list=_format_tool_list(tools),
        )
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Task: {task}"},
        ]
        steps: list[dict] = []

        for _ in range(self.max_steps):
            resp = self.llm.complete(messages)
            raw = resp.content.strip()
            parsed, err = _safe_json_loads(raw)

            if err is not None:
                observation = f"error: could not parse JSON ({err}). Re-emit valid JSON."
                steps.append({"thought": None, "action": None, "observation": observation, "raw": raw})
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": observation})
                continue

            thought = parsed.get("thought")

            if "final" in parsed:
                steps.append({"thought": thought, "action": None, "observation": None, "final": parsed["final"]})
                return AgentResult(final_answer=str(parsed["final"]), steps=steps, stopped_reason="final")

            action = parsed.get("action") or {}
            tool_name = action.get("tool")
            args = action.get("args") or {}

            if tool_name not in tool_map:
                observation = f"error: unknown tool '{tool_name}'. Available: {list(tool_map)}"
            else:
                try:
                    result = tool_map[tool_name].call(**args)
                    observation = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as e:
                    observation = f"error: tool '{tool_name}' raised {type(e).__name__}: {e}"

            steps.append({"thought": thought, "action": action, "observation": observation})
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return AgentResult(
            final_answer="",
            steps=steps,
            stopped_reason="max_steps",
        )
