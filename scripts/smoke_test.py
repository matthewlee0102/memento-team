"""Milestone-1 end-to-end smoke test.

Runs a tiny task through Orchestrator → Worker → ReactAgent → LocalEnv
with the MINIMAL toolset, real LLM (OpenRouter), and an orch_log.

Expected effects:
  * `workspace/.workboard.md` is written during the run
  * `workspace/.orchestrator-log.md` gains one entry after the run
  * `workspace/result.md` is created by the worker
  * Final aggregated output is printed

Prerequisites:
  OPENROUTER_API_KEY must be set in the environment.
"""
from pathlib import Path

from dotenv import load_dotenv

from env.local import LocalEnv
from memory.markdown import MarkdownMemory
from orchestrator.llm import LiteLLM
from orchestrator.orchestrator import Orchestrator
from worker.react import ReactAgent
from worker.role import DEFAULT_ROLE
from worker.toolsets import MINIMAL
from worker.worker import Worker


def main() -> None:
    load_dotenv()
    workspace = Path("workspace").resolve()
    workspace.mkdir(exist_ok=True)
    # Seed a couple of demo files so the counting task has something real to work on.
    (workspace / "alpha.py").write_text("print('a')\nprint('b')\nprint('c')\n", encoding="utf-8")
    (workspace / "beta.py").write_text("x = 1\n", encoding="utf-8")

    env = LocalEnv(root=workspace)
    workboard = MarkdownMemory(workspace / ".workboard.md")
    orch_log = MarkdownMemory(workspace / ".orchestrator-log.md", persistent=True)
    trace_path = workspace / "llm_trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    llm = LiteLLM(trace_path=trace_path, tag="orchestrator")

    def worker_factory(role, wb, sub):
        return Worker(
            agent=ReactAgent(
                llm=LiteLLM(trace_path=trace_path, tag=f"worker_{sub.index}"),
                max_steps=10,
            ),
            role=role,
            tools=MINIMAL,
            env=env,
            workboard=wb,
        )

    orch = Orchestrator(
        llm=llm,
        worker_factory=worker_factory,
        workboard=workboard,
        log_memory=orch_log,
        max_parallel=3,
    )

    task = (
        "Count the number of lines in each Python file directly in the current "
        "working directory. Write a markdown table with columns `file` and `lines` "
        "to `result.md`."
    )
    output = orch.run(task)
    print("=" * 60)
    print("FINAL OUTPUT:")
    print(output)
    print("=" * 60)
    print(f"workboard:  {workspace / '.workboard.md'}")
    print(f"orch_log:   {workspace / '.orchestrator-log.md'}")
    print(f"llm_trace:  {trace_path}  ({_count_lines(trace_path)} calls)")


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


if __name__ == "__main__":
    main()
