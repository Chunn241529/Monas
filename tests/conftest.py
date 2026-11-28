import base64
import wave

import httpx
import pytest

from omni.config import Config

PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture
def cfg(tmp_path):
    return Config(models_dir=tmp_path / "models", ngl=0, keys_file=tmp_path / "keys.json")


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
    def ensure(self, model_id):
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
            'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode())
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hello world"}}]})


@pytest.fixture
def fake_llama():
    return httpx.Client(transport=httpx.MockTransport(_llama_handler))


@pytest.fixture
def fake_llama_null():
    """llama-server hay gửi delta content=null ở đầu stream."""
    sse = (
        'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=sse.encode())))
