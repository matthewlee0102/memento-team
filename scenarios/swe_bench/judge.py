"""J(m_e) for SWE-bench: J = α·(LLM-generated-test pass rate) + (1−α)·(LLM-judge score).

Both components are computed WITHOUT access to the gold patch:
- test component: an independent LLM call writes pytest tests from the issue
  text alone (once per episode, frozen thereafter so J is comparable across
  rounds); pass rate on the current working tree.
- judge component: an LLM grades issue + current diff on a 0-1 rubric.

J is dense → per RC Finding 1, do NOT strict-ascent-gate writes on it.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

from orchestrator.llm import LLM

ALPHA = 0.5
GEN_TEST_FILE = "test_swe_generated.py"

_WRITE_TESTS_PROMPT = """\
You are writing regression tests for a GitHub issue in the `{repo}` library.

Issue:
{issue}

Write a SMALL pytest file (≤4 tests) that FAILS on the buggy code and PASSES
once the issue is correctly fixed. Only use the public `{repo}` API and
stdlib. No network access — use mocks/local objects. If the issue is about an
exception, assert the fixed behaviour.

Output ONLY the Python file content, no markdown fences.
"""

_JUDGE_PROMPT = """\
You are reviewing a candidate fix for a GitHub issue in `{repo}`.

Issue:
{issue}

Candidate diff (may be empty if nothing changed yet):
```diff
{diff}
```

Score how likely this diff correctly and completely fixes the issue.
Consider: does it touch the right code path? is the logic right? side effects?
Output ONLY JSON: {{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}
"""


def _first_json_with(text: str, key: str) -> dict:
    """First balanced JSON object containing `key`, via raw_decode scan.

    A greedy ``{.*}`` regex breaks when a reasoning model emits prose with stray
    braces before/after the JSON ("Expecting value" / "Extra data"). Scan every
    ``{`` and return the first dict that has `key` (else the first parseable dict).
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
            if key in obj:
                return obj
            if not fallback:
                fallback = obj
    return fallback


def _extract_code(text: str) -> str:
    """Pull the actual Python out of an LLM reply.

    Reasoning models emit a long ``Thinking Process:`` prose preamble with the
    real test code buried in a single fenced block (often indented because it
    sits inside a markdown list). So: find all fenced blocks, prefer the largest
    one containing ``def test``, then ``textwrap.dedent`` to undo list-indent.
    Falls back to the whole stripped text when there are no fences.
    """
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        test_blocks = [b for b in blocks if "def test" in b]
        chosen = max(test_blocks or blocks, key=len)
    else:
        # no fences: strip any stray leading/trailing fence markers
        chosen = re.sub(r"\s*```$", "", re.sub(r"^```(?:python)?\s*", "", text.strip()))
    return textwrap.dedent(chosen).strip()


def generate_tests(llm: LLM, issue: str, repo_dir: Path, log=print,
                   max_tries: int = 3, repo: str = "the project") -> Path | None:
    """Test generation with retries; written into the repo. Returns path or None.

    The raw LLM response of every attempt is dumped to ``_gen_test_raw.txt`` so we
    can diagnose failures honestly (empty response vs. no `def test` vs. exception)
    instead of guessing.
    """
    raw_path = repo_dir / "_gen_test_raw.txt"
    transcript: list[str] = []
    for attempt in range(1, max_tries + 1):
        try:
            resp = llm.complete([{"role": "user",
                                  "content": _WRITE_TESTS_PROMPT.format(issue=issue[:6000], repo=repo)}])
            raw = resp.content or ""
            transcript.append(f"===== attempt {attempt} (len={len(raw)}) =====\n{raw}\n")
            body = _extract_code(raw)
            if "def test" not in body:
                log(f"[judge] attempt {attempt}/{max_tries}: no test functions "
                    f"(raw len={len(raw)})")
                continue
            raw_path.write_text("\n".join(transcript))
            path = repo_dir / GEN_TEST_FILE
            path.write_text(body)
            log(f"[judge] generated tests on attempt {attempt} ({len(body)} chars)")
            return path
        except Exception as e:  # noqa: BLE001
            transcript.append(f"===== attempt {attempt} EXCEPTION =====\n{e!r}\n")
            log(f"[judge] attempt {attempt}/{max_tries} failed: {e}")
    raw_path.write_text("\n".join(transcript) if transcript else "(no responses)")
    log(f"[judge] test generation gave up after {max_tries} tries; raw -> {raw_path}")
    return None


def run_generated_tests(repo_dir: Path, timeout: int = 120) -> tuple[float, bool, str]:
    """Run the generated tests on the current tree.

    Returns (pass_rate, ran, summary). ``ran`` is the crucial flag: pytest
    ``error``s (import/collection failures — e.g. a polluted env where the
    package can't even import) mean the test signal is INVALID, not "0% pass".
    A genuine ``failed`` (the bug isn't fixed yet) is a VALID 0% — that's the
    regression signal. The caller must treat ``ran=False`` as "no test signal"
    and fall back to the judge component, NOT as J's test term = 0.
    """
    test_path = repo_dir / GEN_TEST_FILE
    if not test_path.exists():
        return 0.0, False, "no generated tests"
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--no-header", GEN_TEST_FILE],
            cwd=repo_dir, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 0.0, False, "generated tests timed out"
    out = r.stdout + r.stderr

    def _count(pat: str) -> int:
        m = re.search(pat, out)
        return int(m.group(1)) if m else 0

    p = _count(r"(\d+) passed")
    f = _count(r"(\d+) failed")
    e = _count(r"(\d+) error")
    # collection/import error, or pytest usage error (rc>=2 with nothing run) →
    # the env is broken; the test signal is unavailable.
    if e > 0 or (p == 0 and f == 0):
        return 0.0, False, out[-500:]
    rate = p / (p + f)
    return rate, True, out[-500:]


def judge_diff(llm: LLM, issue: str, diff: str, log=print,
               repo: str = "the project") -> tuple[float, str]:
    """LLM-as-judge 0-1 score for the current diff."""
    if not diff.strip():
        return 0.0, "empty diff"
    try:
        resp = llm.complete([{"role": "user", "content": _JUDGE_PROMPT.format(
            issue=issue[:4000], diff=diff[:8000], repo=repo)}])
        d = _first_json_with(resp.content or "", "score")
        score = d.get("score", 0.0)
        if not isinstance(score, (int, float)):
            score = 0.0
        return float(max(0.0, min(1.0, score))), str(d.get("reason", ""))
    except Exception as e:  # noqa: BLE001
        log(f"[judge] judge failed: {e}")
        return 0.0, f"judge error: {e}"


def compute_J(llm: LLM, issue: str, repo_dir: Path, diff: str,
              alpha: float = ALPHA, log=print, repo: str = "the project") -> dict:
    """Dense utility J for the current working tree.

    J = α·test_pass_rate + (1−α)·judge_score   — WHEN the generated tests can run.
    If the tests can't run (broken env / import error), the test term is
    UNAVAILABLE; we fall back to J = judge_score (re-normalized, not α·0) so a
    broken env doesn't masquerade as a low utility. `tests_ran` records which.
    """
    rate, tests_ran, test_out = run_generated_tests(repo_dir)
    score, reason = judge_diff(llm, issue, diff, log=log, repo=repo)
    if tests_ran:
        J = alpha * rate + (1 - alpha) * score
    else:
        J = score  # test signal unavailable → judge only
    return {
        "J": J,
        "test_pass_rate": rate,
        "tests_ran": tests_ran,
        "judge_score": score,
        "judge_reason": reason,
        "test_output_tail": test_out,
    }
