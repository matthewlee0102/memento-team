import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from orchestrator.llm import LLM


@dataclass
class Subtask:
    index: int
    description: str
    role_name: str | None = None  # filled by strategy or left default


@dataclass
class OrchContext:
    task: str
    extras: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DecomposeStrategy(Protocol):
    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]: ...


_DEFAULT_DECOMPOSE_PROMPT = """\
You are a task decomposer. Given a user task, split it into 1-5 self-contained
subtasks that can be executed in parallel. Each subtask must be independently
completable and state its own goal.

Return ONLY a JSON array like:
[{{"description": "..."}}, {{"description": "..."}}]

Task: {task}
"""


def _extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON array in LLM output: {text[:200]}")
    return json.loads(m.group(0))


def default_decompose(llm: LLM, task: str) -> list[Subtask]:
    prompt = _DEFAULT_DECOMPOSE_PROMPT.format(task=task)
    resp = llm.complete([{"role": "user", "content": prompt}])
    items = _extract_json_array(resp.content)
    return [Subtask(index=i, description=item["description"]) for i, item in enumerate(items)]
