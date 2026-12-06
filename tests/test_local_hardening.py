"""Local hardening: llama-server có --api-key, request nội bộ có Bearer, lỗi load model có gợi ý."""
from pathlib import Path

import httpx

from omni import chat, runtime as runtime_mod


class _Cfg:
    models_dir = Path(".")


class _RT:
    config = _Cfg()

    def is_local(self, model_id):
        return True

    def ensure(self, model_id, extra_args=None):
        return "http://fake-llama"

    def api_key(self, model_id):
        return "k-local"


def test_local_chat_sends_api_key():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c = httpx.Client(transport=httpx.MockTransport(handler))
    assert chat.complete(_RT(), "m", [{"role": "user", "content": "x"}], client=c) == "ok"
    assert seen["auth"] == "Bearer k-local"


def test_load_error_hint_pre_tokenizer(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("E llama_model_load: error loading model vocabulary: "
                   "unknown pre-tokenizer type: 'qwen4'\n", encoding="utf-8")
    hint = runtime_mod.load_error_hint(log)
    assert "mn update" in hint


def test_load_error_hint_empty_for_unknown_log(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("all good\n", encoding="utf-8")
    assert runtime_mod.load_error_hint(log) == ""
