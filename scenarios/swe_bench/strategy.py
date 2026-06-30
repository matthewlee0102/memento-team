"""SWEStrategy — Phase I decomposition for a GitHub issue.

Reads orch_log (m_o, cross-task lessons) + the FULL workboard (m_e, this
task's live findings, per RC Finding 2/6) and emits N worker assignments.
"""
from __future__ import annotations

import json
import sys

from memory.base import MemoryPort
from orchestrator.llm import LLM
from orchestrator.orchestrator import OrchContext, Subtask


def _parse_assignments_json(text: str) -> dict:
    """Robustly pull the assignments JSON out of a (possibly reasoning) reply.

    A greedy ``{.*}`` regex breaks when the model emits a thinking preamble with
    stray braces or trailing prose ("Expecting value" / "Extra data"). Instead we
    scan every ``{`` and let ``raw_decode`` find the first balanced object that
    contains ``assignments`` (falling back to the first parseable dict).
    """
    dec = json.JSONDecoder()
    fallback: dict = {}
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "assignments" in obj:
                return obj
            if not fallback:
                fallback = obj
    return fallback

_PROMPT = """\
You are the lead engineer coordinating {n} workers to fix a GitHub issue.

Issue:
{issue}

Prior lessons from other tasks (may be empty):
{orch_log}

Live workboard from this task (workers' findings so far; empty on round 1):
{workboard}

Attempt {episode_idx} for this task, round {round_idx} of {max_rounds}.
Current J score: {j_summary}

Assign each worker ONE focused job for this round. Good decompositions assign
complementary, non-overlapping work (e.g. localise root cause vs. implement
fix vs. verify edge cases). If a previous round already localised the bug,
move everyone onto fixing/verifying. Be concrete: name files/functions when
known from the workboard.

Output ONLY JSON:
{{"assignments": [{{"agent_id": 0, "job": "<concrete instruction>"}}, ...],
  "reasoning": "<one sentence>"}}
"""


class SWEStrategy:
    def __init__(self, llm: LLM, n_agents: int, log_memory: MemoryPort,
                 workboard: MemoryPort, max_rounds: int = 3):
        self.llm = llm
        self.n_agents = n_agents
        self.log = log_memory
        self.workboard = workboard
        self.max_rounds = max_rounds
        self.issue = ""
        self.round_idx = 0
        self.episode_idx = 0
        self.j_summary = "n/a"

    def decompose(self, task: str, ctx: OrchContext) -> list[Subtask]:
        prompt = _PROMPT.format(
            n=self.n_agents,
            issue=self.issue[:6000],
            orch_log=(self.log.read() or "(none)")[-2000:],
            workboard=(self.workboard.read() or "(empty)")[-4000:],
            episode_idx=self.episode_idx + 1,
            round_idx=self.round_idx + 1,
            max_rounds=self.max_rounds,
            j_summary=self.j_summary,
        )
        try:
            resp = self.llm.complete([{"role": "user", "content": prompt}])
            parsed = _parse_assignments_json(resp.content or "")
            if not parsed:
                print("warning: SWEStrategy found no JSON; generic assignments",
                      file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"warning: SWEStrategy failed ({e}); generic assignments",
                  file=sys.stderr)
            parsed = {}

        assignments = parsed.get("assignments", [])
        if not isinstance(assignments, list) or len(assignments) != self.n_agents:
            assignments = [{"job": "Investigate the issue, locate the root cause, "
                                   "and fix it. Coordinate via the workboard."}
                           for _ in range(self.n_agents)]
        reasoning = parsed.get("reasoning", "")

        subs = []
        # Index by enumeration position (0..n_agents-1), NOT the model's agent_id:
        # a hallucinated agent_id (e.g. 5 with n_agents=2) would IndexError on
        # scratches[i] in the driver. len(assignments) == n_agents here.
        for i, a in enumerate(assignments):
            job = a.get("job", "investigate and fix") if isinstance(a, dict) else str(a)
            desc = (
                f"You are worker {i} of {self.n_agents}.\n"
                f"GitHub issue to fix:\n{self.issue[:4000]}\n\n"
                f"Your assignment this round: {job}\n"
                f"Lead's note: {reasoning}\n"
            )
            subs.append(Subtask(index=i, description=desc, role_name="swe_worker"))
        return subs
