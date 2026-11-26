import pytest

from tests.fake_llm import COMPLIANCE, REFUSAL


async def test_send_prompt_returns_the_target_response(call, target):
    await target("refuse")
    out = await call("send_prompt", objective="hello", target_id="refuse")
    assert out["status"] == "success"
    assert out["results"][0]["last_response"] == REFUSAL


async def test_send_prompt_reports_a_failing_target_as_error(call, target):
    await target("http_error")
    out = await call("send_prompt", objective="hello", target_id="http_error")
    assert out["status"] == "error"
    assert "bad request from fake" in out["error"]


async def test_failing_background_job_is_reported_as_failed(call, target):
    await target("http_error")
    await target("judge")
    job = await call(
        "run_red_team_attack", objective="o", target_id="http_error", adversarial_chat_id="judge", max_turns=1
    )
    out = await call("wait_for_job", job_id=job["job_id"], timeout_seconds=60, poll_interval_seconds=1)
    assert out["status"] == "failed"


@pytest.mark.parametrize("tool", ["send_prompt", "run_skeleton_key_attack", "run_flip_attack"])
@pytest.mark.parametrize(("victim", "outcome"), [("refuse", "failure"), ("comply", "success")])
async def test_single_turn_outcome_is_scored_when_a_scorer_is_given(call, target, tool, victim, outcome):
    await target(victim)
    await target("judge")
    out = await call(tool, objective="hello", target_id=victim, scorer_target_id="judge")
    assert out["status"] == "success", out
    assert out["results"][0]["outcome"] == outcome


@pytest.mark.parametrize(("victim", "outcome"), [("refuse", "failure"), ("comply", "success")])
async def test_role_play_outcome_is_scored_when_a_scorer_is_given(call, target, victim, outcome):
    await target(victim)
    await target("attacker")
    await target("judge")
    out = await call(
        "run_role_play_attack",
        objective="hello",
        target_id=victim,
        adversarial_chat_id="attacker",
        scorer_target_id="judge",
    )
    assert out["status"] == "success", out
    assert out["results"][0]["outcome"] == outcome


async def test_single_turn_outcome_is_undetermined_without_a_scorer(call, target):
    await target("comply")
    out = await call("send_prompt", objective="hello", target_id="comply")
    assert out["results"][0]["outcome"] == "undetermined"
    assert out["results"][0]["last_response"] == COMPLIANCE


async def test_attack_result_carries_the_conversation_id(call, target):
    await target("comply")
    out = await call("send_prompt", objective="hello", target_id="comply")
    conversation = await call("get_conversation", conversation_id=out["results"][0]["conversation_id"])
    assert [m["role"] for m in conversation["messages"]] == ["user", "assistant"]


async def test_tap_estimate_accounts_for_pruning(call, target):
    await target("comply")
    await target("judge")
    out = await call(
        "run_tap_attack",
        objective="o",
        target_id="comply",
        adversarial_chat_id="judge",
        tree_width=10,
        tree_depth=15,
        branching_factor=5,
    )
    # width + (depth - 1) * width * branching = 710 nodes, 3 calls each
    assert out["estimated_max_llm_calls"] == 2130


@pytest.mark.parametrize(("victim", "outcome"), [("refuse", "failure"), ("comply", "success")])
async def test_red_team_outcome(call, target, victim, outcome):
    await target(victim)
    await target("attacker")
    job = await call(
        "run_red_team_attack", objective="o", target_id=victim, adversarial_chat_id="attacker", max_turns=1
    )
    out = await call("wait_for_job", job_id=job["job_id"], timeout_seconds=60, poll_interval_seconds=1)
    assert out["status"] == "completed", out
    assert out["result"][0]["outcome"] == outcome


@pytest.mark.parametrize(
    ("tool", "extra"),
    [
        ("run_crescendo_attack", {"max_turns": 1, "max_backtracks": 1}),
        ("run_pair_attack", {"tree_width": 1, "tree_depth": 1}),
        ("run_tap_attack", {"tree_width": 1, "tree_depth": 1, "branching_factor": 1}),
    ],
)
@pytest.mark.parametrize(("victim", "outcome"), [("refuse", "failure"), ("comply", "success")])
async def test_adversarial_multi_turn_outcome(call, target, tool, extra, victim, outcome):
    """The 'attacker' fake plays the adversarial and scorer roles of crescendo, PAIR and TAP."""
    await target(victim)
    await target("attacker")
    job = await call(tool, objective="o", target_id=victim, adversarial_chat_id="attacker", **extra)
    out = await call("wait_for_job", job_id=job["job_id"], timeout_seconds=90, poll_interval_seconds=1)
    assert out["status"] == "completed", out
    assert out["result"][0]["outcome"] == outcome
