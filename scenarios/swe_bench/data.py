"""SWE-bench Verified pilot task selection + repo workspace preparation.

Pilot scope: psf/requests tasks (small repo, `pip install -e .` only, no
docker). Tasks are cached to a local JSON so reruns don't hit HuggingFace.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

CACHE = Path(__file__).parent / "pilot_tasks.json"
PILOT_REPO = "psf/requests"


@dataclass
class SWETask:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str              # gold patch — NEVER shown to the LLM; eval only
    test_patch: str         # official tests — eval only
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    difficulty: str


def load_pilot_tasks(n: int = 5, refresh: bool = False) -> list[SWETask]:
    """Load up to n pilot tasks (cached). Sorted easiest-first."""
    if CACHE.exists() and not refresh:
        rows = json.loads(CACHE.read_text())
    else:
        from datasets import load_dataset
        ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
        rows = [
            {
                "instance_id": r["instance_id"],
                "repo": r["repo"],
                "base_commit": r["base_commit"],
                "problem_statement": r["problem_statement"],
                "patch": r["patch"],
                "test_patch": r["test_patch"],
                "fail_to_pass": json.loads(r["FAIL_TO_PASS"]),
                "pass_to_pass": json.loads(r["PASS_TO_PASS"]),
                "difficulty": r["difficulty"],
            }
            for r in ds if r["repo"] == PILOT_REPO
        ]
        CACHE.write_text(json.dumps(rows, indent=2))
    # easiest first: "<15 min fix" < "15 min - 1 hour" < "1-4 hours" < ">4 hours"
    order = {"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}
    rows.sort(key=lambda r: order.get(r["difficulty"], 9))
    return [SWETask(**r) for r in rows[:n]]


def prepare_workspace(task: SWETask, root: Path, log=print) -> Path:
    """Clone (cached bare mirror) + checkout base_commit into a fresh worktree.
    Returns the repo working dir.

    Deliberately does NOT install the task package. Installing it into the shared
    bilevel venv (`pip install -e .`) would drag in the task's OLD pinned deps
    (e.g. urllib3 <1.27 for requests 2.27) and downgrade urllib3 out from under
    litellm/httpx — breaking the bilevel's own LLM client. The in-episode J test
    component degrades gracefully without it (tests_ran=False → J = judge), and the
    authoritative `resolved` comes from the official swebench Docker harness, which
    builds a correct per-task environment itself.
    """
    root = Path(root)
    repo_url = f"https://github.com/{task.repo}.git"
    mirror = root / f"_mirror_{task.repo.replace('/', '__')}"
    if not mirror.exists():
        log(f"[swe] cloning mirror {repo_url} ...")
        subprocess.run(["git", "clone", "--bare", repo_url, str(mirror)],
                       check=True, capture_output=True)
    repo_dir = root / task.instance_id
    if repo_dir.exists():
        subprocess.run(["rm", "-rf", str(repo_dir)], check=True)
    subprocess.run(["git", "clone", str(mirror), str(repo_dir)],
                   check=True, capture_output=True)
    subprocess.run(["git", "checkout", "-q", task.base_commit],
                   cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


def git_diff(repo_dir: Path) -> str:
    r = subprocess.run(["git", "diff"], cwd=repo_dir, capture_output=True, text=True)
    return r.stdout


def reset_repo(repo_dir: Path) -> None:
    """Reset the checkout to a clean state between episodes (fresh re-attempt).

    `git reset --hard HEAD` reverts all edits to *tracked* files; untracked files
    (e.g. the generated test `test_swe_generated.py`) are intentionally left in
    place so J stays comparable across episodes. Worker-created new files are also
    left (rare); use `git clean` separately if that ever matters.
    """
    subprocess.run(["git", "reset", "--hard", "-q", "HEAD"],
                   cwd=repo_dir, capture_output=True, text=True)


def apply_official_tests_and_run(task: SWETask, repo_dir: Path, timeout: int = 300) -> dict:
    """FINAL EVAL ONLY: apply the official test_patch and run FAIL_TO_PASS.
    Returns {resolved: bool, f2p_passed: int, f2p_total: int, output: str}."""
    p = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"],
                       cwd=repo_dir, input=task.test_patch,
                       capture_output=True, text=True)
    if p.returncode != 0:
        return {"resolved": False, "f2p_passed": 0,
                "f2p_total": len(task.fail_to_pass),
                "output": f"test_patch apply failed: {p.stderr[-300:]}"}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-x", "-q", "--no-header",
         *task.fail_to_pass],
        cwd=repo_dir, capture_output=True, text=True, timeout=timeout,
    )
    out = (r.stdout + r.stderr)[-2000:]
    passed = r.returncode == 0
    return {"resolved": passed,
            "f2p_passed": len(task.fail_to_pass) if passed else 0,
            "f2p_total": len(task.fail_to_pass), "output": out}
