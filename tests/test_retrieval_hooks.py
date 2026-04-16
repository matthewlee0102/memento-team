from pathlib import Path

from memory.markdown import MarkdownMemory
from worker.hooks import (
    StepInfo,
    inject_workboard_top_k,
    inject_scratch_top_k,
)
from worker.retrieval import CosineRetriever, FakeEncoder


def _msgs(system="you are an agent", user="find relevant info"):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def test_inject_workboard_top_k_adds_relevant_sections(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("agent_0", "action=5 (alpha task)")
    wb.append("agent_1", "action=3 (beta task)")
    wb.append("agent_2", "action=7 (alpha related)")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_workboard_top_k(wb, retriever, k=2)
    msgs = hook(_msgs(user="alpha task query"), StepInfo(step_idx=0))

    sys_content = msgs[0]["content"]
    assert "Relevant peer commits" in sys_content
    assert sys_content.count("## agent_") == 2


def test_inject_workboard_top_k_empty_workboard_is_noop(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_workboard_top_k(wb, retriever, k=3)
    msgs_in = _msgs()
    msgs_out = hook(msgs_in, StepInfo(step_idx=0))
    assert msgs_out == msgs_in


def test_inject_workboard_top_k_custom_query_fn(tmp_path: Path):
    wb = MarkdownMemory(tmp_path / "wb.md")
    wb.append("section_a", "content a")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    custom_query = lambda msgs, info: "always this query"
    hook = inject_workboard_top_k(wb, retriever, k=1, query_fn=custom_query)
    msgs = hook(_msgs(), StepInfo(step_idx=0))
    assert "Relevant peer commits" in msgs[0]["content"]


def test_inject_scratch_top_k_adds_relevant_notes(tmp_path: Path):
    sc = MarkdownMemory(tmp_path / "sc.md", persistent=True)
    sc.append("step 0", "I overshot tau by +1")
    sc.append("step 1", "I matched tau perfectly")
    sc.append("step 2", "unrelated weather note")

    retriever = CosineRetriever(encoder=FakeEncoder(dim=16))
    hook = inject_scratch_top_k(sc, retriever, k=2)
    msgs = hook(_msgs(user="what was my tau deviation"), StepInfo(step_idx=0))

    sys_content = msgs[0]["content"]
    assert "Relevant notes" in sys_content
    assert sys_content.count("## step") == 2
