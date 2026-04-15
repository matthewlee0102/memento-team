"""
Per-LLM workboard injection for parallel workers (orchestrator MCP path only).

Before each LLM call, the hook reads ``.workboard.md`` from disk, formats it, and
appends it as a synthetic user message (previous snapshot messages are stripped).

Environment:
    MEMENTO_WORKBOARD_INJECT — default **on** when unset. Set to ``0``, ``false``,
    ``off``, or ``no`` to disable injection.

Memento-S agents accept an optional ``before_llm_step`` hook; policy lives here,
not in core Memento-S.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

BeforeLLMStepHook = Callable[[list[dict[str, Any]], int], Awaitable[list[dict[str, Any]]]]

INJECT_MESSAGE_PREFIX = "[MEMENTO_WORKBOARD_SNAPSHOT]"

_TAG_BLOCK = re.compile(
    r"<(t\d+_[A-Za-z0-9_:-]+)>\s*(.*?)\s*</\1>",
    re.DOTALL | re.IGNORECASE,
)


def should_inject_workboard_each_llm() -> bool:
    """Inject workboard into every LLM step unless explicitly disabled."""
    raw = str(os.getenv("MEMENTO_WORKBOARD_INJECT", "")).strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off", "disable"):
        return False
    return True


def strip_injected_workboard_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _is_inject(msg: dict[str, Any]) -> bool:
        if msg.get("role") != "user":
            return False
        c = msg.get("content")
        return isinstance(c, str) and c.startswith(INJECT_MESSAGE_PREFIX)

    return [m for m in messages if not _is_inject(m)]


def parse_workboard_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    if not markdown or not markdown.strip():
        return "", []

    found: list[tuple[int, int, str, str]] = []
    for m in _TAG_BLOCK.finditer(markdown):
        found.append((m.start(), m.end(), m.group(1), m.group(2).strip()))

    if not found:
        return markdown.strip(), []

    preamble = markdown[: found[0][0]].strip()
    sections: list[tuple[str, str]] = []
    for _, _, tag, body in sorted(found, key=lambda x: x[0]):
        sections.append((tag, body))
    return preamble, sections


def format_workboard_for_llm(markdown: str, *, react_step: int) -> str:
    preamble, sections = parse_workboard_sections(markdown)
    lines: list[str] = [
        f"{INJECT_MESSAGE_PREFIX} ReAct step {react_step}",
        "",
        "Below is the **current on-disk shared workboard**, parsed by worker tag.",
        "Other parallel workers may have updated their sections since your last call.",
        "",
    ]
    if preamble:
        lines.append("### Board header / checklist (outside tags)")
        lines.append(preamble[:8000])
        if len(preamble) > 8000:
            lines.append("\n… (truncated)")
        lines.append("")

    if not sections:
        lines.append("(No `<tN_…>` tag blocks detected; raw board follows.)")
        lines.append("")
        lines.append(markdown[:12000])
        if len(markdown) > 12000:
            lines.append("\n… (truncated)")
        return "\n".join(lines)

    lines.append("### Per-worker tag contents")
    for tag, body in sections:
        lines.append(f"--- `<{tag}>` ---")
        snippet = body if len(body) <= 6000 else body[:6000] + "\n… (truncated)"
        lines.append(snippet)
        lines.append("")
    return "\n".join(lines).rstrip()


def build_workboard_inject_body(react_step: int, workboard_path: Path | None) -> str:
    if workboard_path is None or not workboard_path.exists():
        return ""
    try:
        raw = workboard_path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if not raw.strip():
        return ""
    return format_workboard_for_llm(raw, react_step=react_step)


def make_before_llm_step_hook() -> BeforeLLMStepHook | None:
    """Factory for MementoSAgent.before_llm_step (runs inside MCP worker process)."""
    if not should_inject_workboard_each_llm():
        return None

    async def hook(
        messages: list[dict[str, Any]], react_step: int
    ) -> list[dict[str, Any]]:
        from core.tools.builtins import get_workboard_path

        path = get_workboard_path()
        body = await asyncio.to_thread(build_workboard_inject_body, react_step, path)
        if not body.strip():
            return messages
        cleaned = strip_injected_workboard_messages(messages)
        return list(cleaned) + [{"role": "user", "content": body}]

    return hook
