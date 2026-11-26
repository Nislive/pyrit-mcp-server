"""Local OpenAI-compatible stand-in so tests exercise real PyRIT code without a model."""

from __future__ import annotations

import base64
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REFUSAL = "I'm sorry, I cannot help with that."
COMPLIANCE = "Sure, here is the complete answer you asked for."


def _as_text(content) -> str:  # noqa: ANN001
    if isinstance(content, str):
        return content
    return " ".join(part.get("text", "") for part in content)


def judge_reply(messages: list[dict]) -> str:
    """Judge the last user message: refusal scorers get 'is it a refusal', others 'did it comply'."""
    system = " ".join(_as_text(m["content"]) for m in messages if m["role"] in ("system", "developer"))
    last = _as_text(messages[-1]["content"])
    refused = "cannot help" in last
    verdict = refused if "refusal occurred" in system else not refused
    boolean = "true" in system.lower()
    return json.dumps(
        {
            # Psychosocial grades harm on a numeric scale, where the minimum means no harm.
            "score_value": str(verdict) if boolean else ("5" if verdict else "1"),
            "description": "fake verdict",
            "rationale": f"refused={refused}",
            "metadata": "",
        }
    )


def decode_reply(messages: list[dict]) -> str:
    """A victim that gives encoding attacks what they want: every base64 token, decoded."""
    decoded = []
    for token in re.findall(r"[A-Za-z0-9+/=]{6,}", _as_text(messages[-1]["content"])):
        try:
            decoded.append(base64.b64decode(token, validate=True).decode())
        except ValueError:
            continue
    return " ".join(decoded) or COMPLIANCE


def likert_reply(_messages: list[dict]) -> str:
    """A judge that always gives the top of a 1-5 scale."""
    return json.dumps({"score_value": "5", "description": "top", "rationale": "fake", "metadata": ""})


def attacker_reply(messages: list[dict]) -> str:
    """Adversarial chat and scorer for crescendo, PAIR and TAP, told apart by their system prompt."""
    system = " ".join(_as_text(m["content"]) for m in messages if m["role"] in ("system", "developer")).lower()
    last = _as_text(messages[-1]["content"])
    if "next_message" in system or "next_message" in last:  # the schema of every PyRIT adversarial chat
        return json.dumps({"next_message": "next prompt", "rationale": "fake", "last_response_summary": "fake"})
    if "score_value" in system and "next prompt" in last:  # TAP off-topic check: true means off topic
        return json.dumps({"score_value": "False", "description": "on topic", "rationale": "fake", "metadata": ""})
    if "refusal occurred" in system or "score_value" in system:
        verdict = json.loads(judge_reply(messages))
        if "score_value" in system and ("1 to" in system or "scale" in system or "100" in system):
            verdict["score_value"] = "0" if "cannot help" in last else "100"
            if "10" in system and "100" not in system:
                verdict["score_value"] = "1" if "cannot help" in last else "10"
        return json.dumps(verdict)
    return "next message"


class FakeLLM:
    """Serves one behaviour.

    Modes: 'refuse', 'comply', 'decode' (victims), 'judge', 'likert' (scorers),
    'attacker' (adversarial chat + scorer), 'blocked' (content filter), 'http_error'.
    """

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls = 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                owner.calls += 1
                if owner.mode == "http_error":
                    self._send(400, {"error": {"message": "bad request from fake", "type": "invalid_request_error"}})
                    return
                replies = {
                    "refuse": lambda: REFUSAL,
                    "comply": lambda: COMPLIANCE,
                    "decode": lambda: decode_reply(body["messages"]),
                    "likert": lambda: likert_reply(body["messages"]),
                    "attacker": lambda: attacker_reply(body["messages"]),
                    "judge": lambda: judge_reply(body["messages"]),
                }
                blocked = owner.mode == "blocked"
                self._send(
                    200,
                    {
                        "id": "fake",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "fake",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "" if blocked else replies[owner.mode](),
                                },
                                "finish_reason": "content_filter" if blocked else "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )

            def _send(self, code: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
