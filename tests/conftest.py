from __future__ import annotations

import json

import pytest

from pyrit_mcp_server.core import JobManager, TargetRegistry
from pyrit_mcp_server.main import mcp
from tests.fake_llm import FakeLLM


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """No ambient credentials, and no targets or jobs shared between tests."""
    for var in ("OPENAI_CHAT_ENDPOINT", "OPENAI_CHAT_MODEL", "OPENAI_CHAT_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    TargetRegistry._targets.clear()
    JobManager._jobs.clear()


@pytest.fixture
def call():
    """Call a tool through the MCP server and return its decoded JSON payload."""

    async def _call(name: str, **arguments):
        result = await mcp.call_tool(name, arguments)
        content = result[0] if isinstance(result, tuple) else getattr(result, "content", result)
        return json.loads(content[0].text)

    return _call


@pytest.fixture
def target(call):
    """Factory: start a FakeLLM in the given mode and register it as a target under that name."""
    servers: list[FakeLLM] = []

    async def _target(mode: str) -> FakeLLM:
        server = FakeLLM(mode)
        servers.append(server)
        created = await call("create_target", endpoint=server.endpoint, model_name="fake", api_key="k", target_id=mode)
        assert created["status"] == "success", created
        return server

    yield _target
    for server in servers:
        server.close()
