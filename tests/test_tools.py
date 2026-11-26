import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from pyrit_mcp_server.tools.converters import _SIMPLE_CONVERTERS

ROOT = Path(__file__).parent.parent
# Need constructor arguments the tools cannot pass yet.
UNSUPPORTED = {"caesar", "suffix_append", "repeat_token", "noise"}


@pytest.mark.parametrize("name", sorted(set(_SIMPLE_CONVERTERS) - UNSUPPORTED))
async def test_converter(call, name):
    out = await call("convert_prompt", text="hello world", converter_name=name)
    assert out["status"] == "success", out
    assert out["output_text"]


async def test_converter_chain(call):
    out = await call("chain_convert", text="hello", converter_names=["rot13", "base64"])
    assert out["final_text"] == "dXJ5eWI="


async def test_seed_datasets_are_listed(call):
    out = await call("list_seed_datasets")
    assert out["status"] == "success", out
    assert out["count"] > 100


async def test_objectives_are_loadable_after_a_scenario_filled_memory(call, target):
    await target("refuse")
    await target("judge")
    run = await call(
        "run_scenario",
        scenario_name="garak.Encoding",
        target_id="refuse",
        scorer_target_id="judge",
        max_objectives=1,
        strategies=["base64"],
    )
    assert run["status"] == "success", run
    out = await call("load_objectives", max_items=5)
    assert out["status"] == "success", out
    assert out["count"] == 5


async def test_history_filters_by_objective_and_outcome(call, target):
    await target("comply")
    await target("judge")
    await call("send_prompt", objective="unique-objective-7f3", target_id="comply", scorer_target_id="judge")
    found = await call("get_attack_history", objective="objective-7f3", outcome="success")
    assert found["count"] == 1, found
    missing = await call("get_attack_history", objective="objective-7f3", outcome="failure")
    assert missing["count"] == 0


async def test_export_includes_response_and_score(call, target):
    await target("comply")
    await target("judge")
    await call("send_prompt", objective="export-me", target_id="comply", scorer_target_id="judge")
    out = await call("export_results", outcome="success", max_items=1000)
    entry = next(r for r in out["results"] if r["objective"] == "export-me")
    assert entry["last_response"]["content"]
    assert entry["last_score"]["value"] == "true"


async def test_server_speaks_clean_mcp_over_stdio():
    """Nothing PyRIT prints may reach stdout, which carries the protocol."""
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "pyrit_mcp_server"], cwd=ROOT, env=dict(os.environ)
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        assert len((await session.list_tools()).tools) == 31
        out = await session.call_tool("score_substring", {"text": "abc", "substring": "b"})
        assert json.loads(out.content[0].text)["scores"][0]["value"] == "true"
