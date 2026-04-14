from pathlib import Path
from env.local import LocalEnv
from worker.tools.fs import make_fs_tools
from worker.tools.shell import make_shell_tools


def test_read_write_tools(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    tools = {t.name: t for t in make_fs_tools(env)}
    tools["write_file"].call(path="x.txt", content="hello")
    assert tools["read_file"].call(path="x.txt") == "hello"


def test_run_shell_tool(tmp_path: Path):
    env = LocalEnv(root=tmp_path)
    tool = make_shell_tools(env)[0]
    out = tool.call(cmd="echo hi")
    assert "hi" in out["stdout"]
    assert out["exit_code"] == 0
