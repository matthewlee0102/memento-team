from env.base import Environment
from worker.tool import Tool


def make_fs_tools(env: Environment) -> list[Tool]:
    def _read_file(path: str) -> str:
        return env.fs_read(path)

    def _write_file(path: str, content: str) -> str:
        env.fs_write(path, content)
        return f"wrote {len(content)} chars to {path}"

    return [
        Tool(
            name="read_file",
            description="Read a text file relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            func=_read_file,
        ),
        Tool(
            name="write_file",
            description="Overwrite a text file relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            func=_write_file,
        ),
    ]
