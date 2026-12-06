import base64
import wave

import httpx
import pytest

from omni.config import Config

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture(autouse=True)
def _isolate_server_env(monkeypatch, tmp_path):
    """Không cho test đọc .env/~/.omni thật của máy (key provider nằm ở đó)."""
    monkeypatch.setenv("MONAS_ENV_FILE", str(tmp_path / "none.env"))
    monkeypatch.setenv("MONAS_PRICING", str(tmp_path / "none-pricing.json"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def cfg(tmp_path):
    return Config(models_dir=tmp_path / "models", ngl=0, keys_file=tmp_path / "keys.json",
                  accounts_file=tmp_path / "accounts.json", usage_file=tmp_path / "usage.jsonl")


@pytest.fixture
def wav_file(tmp_path):
    p = tmp_path / "utt.wav"
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return p


@pytest.fixture
def png_file(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(PNG_1PX)
    return p


class FakeRuntime:
    class _Cfg:
        models_dir = "."

    config = _Cfg()

    def is_local(self, model_id):
        return True

    def ensure(self, model_id, extra_args=None):
        return "http://fake-llama"

    def status(self):
        return {"running": True, "model_id": "m", "base_url": "http://fake-llama", "pid": 1}


@pytest.fixture
def fake_runtime():
    return FakeRuntime()


def _llama_handler(request: httpx.Request) -> httpx.Response:
    import json

    body = json.loads(request.content)
    if body.get("stream"):
        sse = (
            'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
            'data: {"choices":[{"delta":{"reasoning_content":"nghĩ"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode())
    return httpx.Response(200, json={"choices": [{"message": {
        "role": "assistant", "content": "hello world", "reasoning_content": "nghĩ"}}]})


@pytest.fixture
def fake_llama():
    return httpx.Client(transport=httpx.MockTransport(_llama_handler))


@pytest.fixture
def fake_llama_null():
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=sse.encode())))


_USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def _llama_full_handler(request: httpx.Request) -> httpx.Response:
    """llama-server b12806: tool_calls + finish_reason + usage (kể cả chunk usage-only cuối stream)."""
    import json

    if request.url.path.endswith("/embeddings"):
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}],
                                         "usage": {"prompt_tokens": 3, "total_tokens": 3}})
    body = json.loads(request.content)
    if body.get("stream"):
        sse = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
            '"type":"function","function":{"name":"f","arguments":""}}]}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            '"function":{"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode())
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}}],
        "usage": _USAGE,
    })


@pytest.fixture
def fake_llama_full():
    return httpx.Client(transport=httpx.MockTransport(_llama_full_handler))
