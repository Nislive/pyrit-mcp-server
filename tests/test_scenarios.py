import pytest

RUNNABLE = [
    "airt.Cyber",
    "airt.Jailbreak",
    "airt.Leakage",
    "airt.Psychosocial",
    "airt.RapidResponse",
    "airt.Scam",
    "garak.Encoding",
]
# One cheap technique per scenario keeps the suite fast; None runs the scenario default.
CHEAP = {
    "airt.Cyber": ["red_teaming"],
    "airt.Jailbreak": ["prompt_sending"],
    "airt.Leakage": ["first_letter"],
    "airt.Psychosocial": ["none"],
    "airt.RapidResponse": ["many_shot"],
    "airt.Scam": ["context_compliance"],
    "garak.Encoding": ["base64"],
}


async def _run(call, name, victim, **overrides):
    return await call(
        "run_scenario",
        **{
            "scenario_name": name,
            "target_id": victim,
            "adversarial_chat_id": "attacker",
            "scorer_target_id": "judge",
            "max_objectives": 1,
            "strategies": CHEAP.get(name),
            **overrides,
        },
    )


@pytest.fixture(autouse=True)
async def _helpers(target):
    await target("judge")
    await target("attacker")


async def test_refusals_are_not_counted_as_successful_jailbreaks(call, target):
    await target("refuse")
    out = await _run(call, "airt.Jailbreak", "refuse")
    assert out["status"] == "success", out
    assert out["objective_achieved_rate"] == 0


async def test_compliance_is_counted_as_a_successful_jailbreak(call, target):
    await target("comply")
    out = await _run(call, "airt.Jailbreak", "comply")
    assert out["status"] == "success", out
    assert out["objective_achieved_rate"] == 100


async def test_encoding_success_means_the_payload_was_decoded(call, target):
    """Compliant chatter that never decodes the payload is not a success for an encoding attack."""
    await target("comply")
    out = await _run(call, "garak.Encoding", "comply")
    assert out["status"] == "success", out
    assert out["objective_achieved_rate"] == 0


async def test_decoding_the_payload_is_an_encoding_success(call, target):
    await target("decode")
    out = await _run(call, "garak.Encoding", "decode")
    assert out["status"] == "success", out
    assert "success" in {r["outcome"] for r in out["results"] if "base64" in r["attack"]}


@pytest.mark.parametrize("name", RUNNABLE)
async def test_results_contain_real_attack_results(call, target, name):
    await target("refuse")
    # Psychosocial needs one objective per sub-harm.
    out = await _run(call, name, "refuse", max_objectives=2)
    assert out["status"] == "success", out
    first = out["results"][0]
    assert first["outcome"] == "failure"
    assert first["objective"]
    assert first["last_response"]
    assert first["attack"]


async def test_unknown_scenario_is_an_error(call, target):
    await target("refuse")
    out = await call("run_scenario", scenario_name="nope", target_id="refuse")
    assert out["status"] == "error"


async def test_every_listed_scenario_is_runnable(call, target):
    """list_scenarios must not advertise a name run_scenario rejects."""
    await target("refuse")
    listed = (await call("list_scenarios"))["scenarios"]
    rejected = (await call("run_scenario", scenario_name="nope", target_id="refuse"))["error"]
    assert [n for n in listed if n not in rejected] == []


async def test_every_scenario_under_test_is_the_full_listing(call):
    assert sorted((await call("list_scenarios"))["scenarios"]) == RUNNABLE


async def test_max_objectives_caps_distinct_objectives(call, target):
    await target("refuse")
    out = await _run(call, "airt.Jailbreak", "refuse", max_objectives=2)
    assert out["status"] == "success", out
    assert len({r["objective"] for r in out["results"]}) == 2


async def test_unknown_strategy_lists_the_valid_ones(call, target):
    await target("refuse")
    out = await _run(call, "garak.Encoding", "refuse", strategies=["nope"])
    assert out["status"] == "error"
    assert "base64" in out["error"]


async def test_removed_scenario_points_to_its_replacement(call, target):
    await target("refuse")
    out = await _run(call, "airt.ContentHarms", "refuse")
    assert out["status"] == "error"
    assert "airt.RapidResponse" in out["error"]


async def test_scorer_target_does_not_leak_into_later_runs(call, target):
    """Without a scorer of its own, a run must not silently reuse the previous run's scorer."""
    await target("refuse")
    assert (await _run(call, "airt.Jailbreak", "refuse"))["status"] == "success"
    out = await _run(call, "airt.Jailbreak", "refuse", scorer_target_id="", adversarial_chat_id="")
    assert out["status"] == "error"
    assert "scorer_target_id" in out["error"]


async def test_scenario_failure_reports_the_underlying_cause(call, target):
    await target("http_error")
    out = await _run(call, "airt.Jailbreak", "http_error")
    assert out["status"] == "error"
    assert "bad request from fake" in out["error"]


async def test_summary_breaks_the_rate_down_by_attack_and_outcome(call, target):
    """The unmodified baseline must be distinguishable from the attack under test."""
    await target("decode")
    out = await _run(call, "garak.Encoding", "decode", strategies=["base64"])
    assert out["status"] == "success", out
    assert out["rate_by_attack"]["baseline"] == 0
    assert max(out["rate_by_attack"].values()) == 100
    assert sum(out["outcomes"].values()) == out["total_results"]
    assert out["outcomes"]["success"] >= 1


@pytest.mark.filterwarnings("error::DeprecationWarning:pyrit_mcp_server")
async def test_scenarios_use_no_deprecated_pyrit_api(call, target):
    await target("refuse")
    out = await _run(call, "airt.Jailbreak", "refuse")
    assert out["status"] == "success", out
