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


def test_assign_to_job_really_assigns():
    """Job Object fail-safe: process phải THẬT SỰ vào job — trước đây NameError `ctypes` bị nuốt."""
    import os
    if os.name != "nt":
        return
    import subprocess
    import sys
    import ctypes

    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        runtime_mod._assign_to_job(p)
        h = getattr(p, "_handle")  # Windows-only
        injob = ctypes.c_bool()
        assert ctypes.windll.kernel32.IsProcessInJob(h, runtime_mod._JOB, ctypes.byref(injob))
        assert injob.value, "process không vào job — app thoát sẽ không tự giết llama-server"
    finally:
        p.kill()


def test_ensure_rejects_mismatched_args(tmp_path, monkeypatch):
    """Reuse instance phải đúng args đã spawn: embed (--embeddings) ≠ chat — chặn rõ, không 501."""
    import json
    import pytest

    from omni.config import Config

    (tmp_path / "state.json").write_text(json.dumps({
        "m": {"pid": 1, "port": 1, "base_url": "http://fake", "api_key": "k", "args": ["--embeddings"]}}),
        encoding="utf-8")
    monkeypatch.setattr(runtime_mod.LlamaRuntime, "_alive", staticmethod(lambda pid: True))
    monkeypatch.setattr(runtime_mod.LlamaRuntime, "_healthy", lambda self, url: True)
    rt = runtime_mod.LlamaRuntime(Config(models_dir=tmp_path))
    with pytest.raises(RuntimeError, match="chế độ khác"):
        rt.ensure("m")  # chat gọi khi server đang chạy embed
    assert rt.ensure("m", extra_args=("--embeddings",)) == "http://fake"  # args khớp → reuse
