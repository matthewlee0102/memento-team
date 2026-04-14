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
                "properties": {"path": {"type": "string", "description": "File path relative to workspace root."}},
                "required": ["path"],
                "additionalProperties": False,
            },
            func=_read_file,
        ),
        Tool(
            name="write_file",
            description="Overwrite a text file relative to workspace root.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path relative to workspace root."}, "content": {"type": "string", "description": "Full file contents (overwrites if exists)."}},
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            func=_write_file,
        ),
    ]
