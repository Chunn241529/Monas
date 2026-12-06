"""P0: usage/metering + tool calling passthrough + /v1/embeddings."""
import json

from fastapi.testclient import TestClient

from omni import usage as usage_mod
from omni.server import create_app


def _client(cfg, fake_runtime):
    return TestClient(create_app(cfg, fake_runtime))


MSGS = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]


def test_non_stream_returns_tool_calls_usage_and_finish(cfg, fake_runtime, fake_llama_full, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama_full)
    r = _client(cfg, fake_runtime).post("/v1/chat/completions", json={
        "model": "x", "messages": MSGS, "tools": TOOLS, "tool_choice": "auto"})
    body = r.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"] == {"name": "f", "arguments": "{}"}
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def test_non_stream_logs_usage(cfg, fake_runtime, fake_llama_full, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama_full)
    _client(cfg, fake_runtime).post("/v1/chat/completions", json={"model": "x", "messages": MSGS})
    rows = usage_mod.load(cfg.usage_file)
    assert len(rows) == 1
    assert (rows[0]["user"], rows[0]["model"], rows[0]["prompt"]) == ("local", "x", 11)


def test_tools_forwarded_and_model_immutable(cfg, fake_runtime, monkeypatch):
    import httpx
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    real = httpx.Client
    monkeypatch.setattr("omni.chat.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler)))
    _client(cfg, fake_runtime).post("/v1/chat/completions", json={
        "model": "x", "messages": MSGS, "tools": TOOLS, "tool_choice": "auto", "bogus": 1})
    assert seen["tools"] == TOOLS and seen["tool_choice"] == "auto"
    assert "bogus" not in seen


def test_stream_emits_tool_call_and_finish_chunks(cfg, fake_runtime, fake_llama_full, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama_full)
    r = _client(cfg, fake_runtime).post("/v1/chat/completions",
                                        json={"model": "x", "messages": MSGS, "stream": True})
    body = r.text
    events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data: {")]
    tool = [e for e in events if e["choices"] and e["choices"][0]["delta"].get("tool_calls")]
    assert tool and tool[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "f"
    assert [e["choices"][0]["finish_reason"] for e in events
            if e["choices"] and e["choices"][0]["finish_reason"]] == ["tool_calls"]
    assert body.rstrip().endswith("data: [DONE]")
    assert usage_mod.load(cfg.usage_file)[0]["completion"] == 7  # usage-only chunk vẫn được ghi


def test_stream_usage_chunk_only_when_requested(cfg, fake_runtime, fake_llama_full, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama_full)
    c = _client(cfg, fake_runtime)
    plain = c.post("/v1/chat/completions", json={"model": "x", "messages": MSGS, "stream": True}).text
    asked = c.post("/v1/chat/completions", json={
        "model": "x", "messages": MSGS, "stream": True,
        "stream_options": {"include_usage": True}}).text
    assert '"choices":[]' not in plain  # không xin → không bắn chunk usage
    assert '"choices":[],"usage":{"prompt_tokens":11' in asked.replace(" ", "")
    assert asked.rstrip().endswith("data: [DONE]")


def test_embeddings_endpoint(cfg, fake_runtime, fake_llama_full, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama_full)
    r = _client(cfg, fake_runtime).post("/v1/embeddings", json={"input": "hi"})
    body = r.json()
    assert body["object"] == "list"
    assert body["data"][0]["embedding"] == [0.1, 0.2]
    assert usage_mod.load(cfg.usage_file)[0]["kind"] == "embed"
