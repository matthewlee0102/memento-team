import pytest
from pathlib import Path

from orchestrator.llm import FakeLLM
from env.local import LocalEnv


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def env(workspace: Path) -> LocalEnv:
    return LocalEnv(root=workspace)


@pytest.fixture
def fake_llm_factory():
    def _make(script: list[str]) -> FakeLLM:
        return FakeLLM(script)
    return _make
