"""Prüft die echte Claude-Anbindung gegen einen simulierten API-Server (ohne Netz/Key)."""

import json

import anthropic
import httpx2
import pytest

from coach.llm import prompts, schemas
from coach.llm.backend import ClaudeBackend, LLMError, LLMRequest


def _sse(events: list[tuple[str, dict]]) -> bytes:
    return b"".join(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events)


def _stream_body(text: str, stop_reason: str = "end_turn") -> bytes:
    usage = {"input_tokens": 1200, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4800}
    return _sse([
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                           "usage": {"output_tokens": 321}}),
        ("message_stop", {"type": "message_stop"}),
    ])


OVERVIEW = schemas.MatchOverview(
    is_valorant=True, content_type="match", map="Ascent", agent="Jett", game_mode="Competitive",
    final_score="13:9", rounds=[], hud_notes="", observations=["Viel Aggression"],
)


def _backend(settings, handler):
    client = anthropic.Anthropic(
        api_key="test-key", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeBackend(settings.model_copy(update={"llm_backend": "anthropic"}), client=client)


def _request() -> LLMRequest:
    return LLMRequest(
        task="overview",
        system=prompts.system_blocks(prompts.OVERVIEW_TASK),
        content=[prompts.text_block("Test"), prompts.image_block(b"\xff\xd8\xff\xd9")],
        output_model=schemas.MatchOverview,
        effort="low",
    )


def test_request_shape_and_parsing(settings):
    captured = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_stream_body(OVERVIEW.model_dump_json()))

    result, usage = _backend(settings, handler).run(_request())

    body = captured["body"]
    assert captured["url"].endswith("/v1/messages?beta=true") or captured["url"].endswith("/v1/messages")
    assert body["model"] == "claude-opus-5-5"
    assert body["stream"] is True
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in captured["headers"]["anthropic-beta"]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][0]["content"][1]["source"]["media_type"] == "image/jpeg"
    assert "temperature" not in body and "budget_tokens" not in json.dumps(body["thinking"])

    assert isinstance(result, schemas.MatchOverview) and result.final_score == "13:9"
    assert usage.cache_read_input_tokens == 4800 and usage.output_tokens == 321


def test_fallback_can_be_disabled(settings):
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        captured["headers"] = dict(request.headers)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_stream_body(OVERVIEW.model_dump_json()))

    backend = _backend(settings, handler)
    backend.settings = backend.settings.model_copy(update={"refusal_fallback": False})
    backend.run(_request())
    assert "fallbacks" not in captured["body"]
    assert "server-side-fallback" not in captured["headers"].get("anthropic-beta", "")


def test_refusal_and_auth_errors(settings):
    def refusal(request):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=_stream_body("", stop_reason="refusal"))

    with pytest.raises(LLMError, match="abgelehnt"):
        _backend(settings, refusal).run(_request())

    def unauthorized(request):
        return httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})

    with pytest.raises(LLMError, match="Zugangsdaten"):
        _backend(settings, unauthorized).run(_request())
