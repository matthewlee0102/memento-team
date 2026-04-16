"""Hook protocol + reference implementations for ReactAgent.

Hooks let users splice arbitrary read/write logic around each LLM call without
modifying the agent core. Pre-hooks see (messages, step_info) and return possibly-
modified messages. Post-hooks see a fully-populated step_info and return None
(side-effect only).
"""
import sys
from dataclasses import dataclass
from typing import Any, Callable

from memory.base import MemoryPort


@dataclass
class StepInfo:
    """Snapshot of one ReAct step. Pre-hook receives this with raw_response /
    parsed_action / observation = None. Post-hook receives a populated copy."""
    step_idx: int
    raw_response: str | None = None
    parsed_action: dict | None = None
    observation: str | None = None


PreStepHook = Callable[[list[dict], StepInfo], list[dict]]
PostStepHook = Callable[[StepInfo], None]


def inject_workboard_on_start(workboard: MemoryPort) -> PreStepHook:
    """Pre-hook: on step_idx == 0 only, append a 'Current workboard:' block to the
    system message. Other steps pass through. Cheap, non-invasive context bootstrap."""

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        if info.step_idx != 0:
            return messages
        text = workboard.read().strip()
        if not text:
            return messages
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\nCurrent workboard:\n{text}"
        else:
            out.insert(0, {"role": "system", "content": f"Current workboard:\n{text}"})
        return out

    return hook


def inject_workboard_every_step(workboard: MemoryPort) -> PreStepHook:
    """Pre-hook: every step, append the latest workboard read to the system message.
    Reserved for heavy-coordination scenarios — pays token cost continuously."""

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = workboard.read().strip()
        if not text:
            return messages
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\nCurrent workboard:\n{text}"
        else:
            out.insert(0, {"role": "system", "content": f"Current workboard:\n{text}"})
        return out

    return hook


def record_step_to_scratch(scratch: MemoryPort) -> PostStepHook:
    """Post-hook: append a one-line summary of every step to the worker's scratch.
    Useful for debug/trace, not used by GS by default."""

    def hook(info: StepInfo) -> None:
        tool = (info.parsed_action or {}).get("tool")
        obs = (info.observation or "").splitlines()[0][:120] if info.observation else ""
        scratch.append(f"step {info.step_idx}", f"tool={tool} obs={obs}")

    return hook


def safe_call_pre_hook(
    hook: PreStepHook | None, messages: list[dict], info: StepInfo
) -> list[dict]:
    """Call a pre-hook. On exception, log to stderr and return the original messages."""
    if hook is None:
        return messages
    try:
        return hook(messages, info)
    except Exception as e:  # noqa: BLE001
        print(f"warning: pre_step_hook raised {type(e).__name__}: {e}", file=sys.stderr)
        return messages


def safe_call_post_hook(hook: PostStepHook | None, info: StepInfo) -> None:
    """Call a post-hook. On exception, log to stderr and continue."""
    if hook is None:
        return
    try:
        hook(info)
    except Exception as e:  # noqa: BLE001
        print(f"warning: post_step_hook raised {type(e).__name__}: {e}", file=sys.stderr)


# ── Retrieval helpers ────────────────────────────────────────────────────

import re as _re


def _split_md_sections(text: str) -> list[str]:
    """Split a markdown text on H2 headers (`## <name>`), returning each section
    as a single string INCLUDING its header. Empty sections are skipped."""
    parts = _re.split(r"(?m)^(?=## )", text)
    return [p.strip() for p in parts if p.strip()]


def _default_query_fn(messages: list[dict], info: "StepInfo") -> str:
    """Return the content of the last user message, or falling back to the last
    message of any role. Used as the default query for retrieval hooks."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    if messages:
        return messages[-1].get("content", "")
    return ""


# ── Retrieval hook factories ─────────────────────────────────────────────

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from worker.retrieval import Retriever


def inject_workboard_top_k(
    workboard: MemoryPort,
    retriever: "Retriever",
    k: int = 5,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Pre-hook: read workboard, split by H2 section, retrieve top-k most
    relevant to the query, inject as a 'Relevant peer commits:' block into the
    system message. Default query_fn = last user message content."""
    _qfn = query_fn or _default_query_fn

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = workboard.read().strip()
        if not text:
            return messages
        sections = _split_md_sections(text)
        if not sections:
            return messages
        query = _qfn(messages, info)
        results = retriever.retrieve(query=query, corpus=sections, k=k)
        if not results:
            return messages
        top_sections = [sections[idx] for idx, _ in results]
        block = "Relevant peer commits:\n" + "\n".join(top_sections)
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\n{block}"
        else:
            out.insert(0, {"role": "system", "content": block})
        return out

    return hook


def inject_scratch_top_k(
    scratch: MemoryPort,
    retriever: "Retriever",
    k: int = 3,
    query_fn: Callable[[list[dict], StepInfo], str] | None = None,
) -> PreStepHook:
    """Pre-hook: read agent scratch, split by H2 section, retrieve top-k most
    relevant to the query, inject as a 'Relevant notes:' block into the system
    message. Same shape as inject_workboard_top_k but targets per-agent memory."""
    _qfn = query_fn or _default_query_fn

    def hook(messages: list[dict], info: StepInfo) -> list[dict]:
        text = scratch.read().strip()
        if not text:
            return messages
        sections = _split_md_sections(text)
        if not sections:
            return messages
        query = _qfn(messages, info)
        results = retriever.retrieve(query=query, corpus=sections, k=k)
        if not results:
            return messages
        top_sections = [sections[idx] for idx, _ in results]
        block = "Relevant notes:\n" + "\n".join(top_sections)
        out = [dict(m) for m in messages]
        if out and out[0]["role"] == "system":
            out[0]["content"] = out[0]["content"] + f"\n\n{block}"
        else:
            out.insert(0, {"role": "system", "content": block})
        return out

    return hook
