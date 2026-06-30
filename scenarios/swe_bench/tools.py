"""Worker tools for SWE-bench: scoped to the task's repo checkout."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from memory.base import MemoryPort
from worker.tool import Tool


def _safe(repo_dir: Path, rel: str) -> Path:
    root = repo_dir.resolve()
    p = (repo_dir / rel).resolve()
    # Proper containment: p is root itself or a descendant. A string prefix check
    # ("/repo".startswith) would wrongly admit a sibling like "/repo-evil".
    if p != root and root not in p.parents:
        raise ValueError(f"path escapes repo: {rel}")
    return p


def make_swe_tools(repo_dir: Path, workboard: MemoryPort, agent_id: int) -> list[Tool]:
    repo_dir = Path(repo_dir)
    section = f"agent_{agent_id}"

    def _list_files(path: str = ".") -> str:
        p = _safe(repo_dir, path)
        if not p.is_dir():
            return f"not a directory: {path}"
        items = sorted(p.iterdir())
        return "\n".join(
            (f"{i.name}/" if i.is_dir() else i.name)
            for i in items if i.name != ".git"
        )[:3000] or "(empty)"

    def _read_file(path: str, offset: int = 1, limit: int = 300) -> str:
        p = _safe(repo_dir, path)
        if not p.is_file():
            return f"not a file: {path}"
        lines = p.read_text(errors="replace").splitlines()
        n = len(lines)
        start = max(1, int(offset))
        if start > n:
            return f"[file {path}: {n} lines] offset {start} is past the end of the file"
        end = min(n, start - 1 + max(1, int(limit)))
        body = "\n".join(f"{i}\t{lines[i-1]}" for i in range(start, end + 1))
        head = f"[file {path}: {n} lines; showing {start}-{end}]\n"
        tail = ""
        if end < n:
            tail = f"\n... [{n-end} more lines; call read_file with offset={end+1} to continue]"
        return head + body + tail

    def _search(pattern: str) -> str:
        r = subprocess.run(
            ["grep", "-rn", "--include=*.py", "-m", "40", pattern, "."],
            cwd=repo_dir, capture_output=True, text=True,
        )
        return (r.stdout or "(no matches)")[:3000]

    def _edit_file(path: str, old: str, new: str) -> str:
        p = _safe(repo_dir, path)
        if not p.is_file():
            return f"not a file: {path}"
        text = p.read_text()
        n = text.count(old)
        if n == 0:
            return "old string not found — read the file and copy exactly"
        if n > 1:
            return f"old string occurs {n} times — provide more context to make it unique"
        p.write_text(text.replace(old, new, 1))
        return f"edited {path}"

    def _run_tests(args: str = "") -> str:
        cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-x"]
        if args.strip():
            cmd += args.split()
        try:
            r = subprocess.run(cmd, cwd=repo_dir, capture_output=True,
                               text=True, timeout=120)
            return (r.stdout + r.stderr)[-2500:]
        except subprocess.TimeoutExpired:
            return "pytest timed out (120s)"

    def _submit_reflection(content: str) -> str:
        text = (content or "").strip()[:800]
        if not text:
            return "rejected: empty"
        workboard.edit(f"{section}_reflection", text)
        return "reflection published"

    def T(name, desc, schema, fn):
        return Tool(name=name, description=desc, input_schema=schema, func=fn)

    s_path = {"type": "object", "properties": {"path": {"type": "string"}},
              "required": ["path"], "additionalProperties": False}
    return [
        T("list_files", "List a directory in the repo.",
          {"type": "object", "properties": {"path": {"type": "string", "default": "."}},
           "additionalProperties": False}, _list_files),
        T("read_file",
          "Read a file (line-numbered). Use offset+limit to page through long "
          "files; offset is the 1-based start line, limit the line count (default 300).",
          {"type": "object", "properties": {
              "path": {"type": "string"},
              "offset": {"type": "integer", "default": 1},
              "limit": {"type": "integer", "default": 300}},
           "required": ["path"], "additionalProperties": False}, _read_file),
        T("search", "grep -rn a pattern across the repo's .py files.",
          {"type": "object", "properties": {"pattern": {"type": "string"}},
           "required": ["pattern"], "additionalProperties": False}, _search),
        T("edit_file", "Exact-string replacement in a file (old must be unique).",
          {"type": "object", "properties": {
              "path": {"type": "string"}, "old": {"type": "string"},
              "new": {"type": "string"}},
           "required": ["path", "old", "new"], "additionalProperties": False}, _edit_file),
        T("run_tests", "Run pytest in the repo, optionally with args (file/node id).",
          {"type": "object", "properties": {"args": {"type": "string", "default": ""}},
           "additionalProperties": False}, _run_tests),
        T("submit_reflection", "Publish a short note to the shared workboard.",
          {"type": "object", "properties": {"content": {"type": "string"}},
           "required": ["content"], "additionalProperties": False}, _submit_reflection),
    ]
