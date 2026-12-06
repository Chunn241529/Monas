"""9router gateway: định tuyến model trả tiền, key server-side, cost USD do gateway báo."""
import json
from pathlib import Path

import httpx
import pytest

from omni import chat, cloud

MODELS_DIR = Path(".")


class _NoSpawn:
    """Model remote không được spawn llama-server."""

    class _Cfg:
        models_dir = MODELS_DIR

    config = _Cfg()

    def is_local(self, model_id):
        return False

    def ensure(self, *a, **k):
        raise AssertionError("model 9router không được spawn llama-server")


def test_local_model_detection_by_manifest(tmp_path):
    from omni import runtime

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"llama-local": {"kind": "llm", "dest": "d", "files": ["a.gguf"]},
         "emb": {"kind": "embed", "dest": "e", "files": ["b.gguf"]},
         "voice": {"kind": "tts", "dest": "v", "files": ["c.onnx"]}}), encoding="utf-8")
    assert runtime.is_local(tmp_path, "ds/deepseek-chat") is False  # chưa pull → 9router
    assert runtime.is_local(tmp_path, "llama-local") is True
    assert runtime.is_local(tmp_path, "emb") is True
    assert runtime.is_local(tmp_path, "voice") is False  # tts không chat được


def test_require_reads_key_and_alias(monkeypatch):
    monkeypatch.delenv("NINEROUTER_KEY", raising=False)
    monkeypatch.delenv("MONAS_9ROUTER_KEY", raising=False)
    assert cloud.mode() == "relay" and cloud.require() == ""  # không key = máy end user, relay
    monkeypatch.setenv("NINEROUTER_KEY", "sk-9r")
    assert cloud.mode() == "gateway" and cloud.require() == "sk-9r"
    monkeypatch.delenv("NINEROUTER_KEY")
    monkeypatch.setenv("MONAS_9ROUTER_KEY", "sk-alias")
    assert cloud.require() == "sk-alias"


def test_client_points_at_gateway(monkeypatch):
    monkeypatch.setenv("NINEROUTER_KEY", "sk-9r")
    monkeypatch.setenv("MONAS_9ROUTER", "http://127.0.0.1:9999/")
    c = cloud.client()
    assert str(c.base_url) == "http://127.0.0.1:9999"
    assert c.headers["authorization"] == "Bearer sk-9r"
    c.close()


def test_complete_routes_remote_model_to_gateway(monkeypatch):
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        # 9router: non-stream vẫn trả content-type SSE + đuôi data: [DONE]
        body = {"choices": [{"finish_reason": "stop", "message": {
            "content": "hi", "reasoning_content": "nghĩ"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.00042}}
        return httpx.Response(200, content=(json.dumps(body) + "data: [DONE]").encode(),
                              headers={"content-type": "text/event-stream"})

    monkeypatch.setenv("NINEROUTER_KEY", "sk-test")
    real = httpx.Client
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    meta = {}
    assert chat.complete(_NoSpawn(), "ds/deepseek-chat", [{"role": "user", "content": "x"}],
                         meta=meta) == "hi"
    assert seen["url"] == "http://localhost:20128/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert meta["reasoning_content"] == "nghĩ"
    assert cloud.cost_of(meta["usage"]) == pytest.approx(0.00042)


def test_local_model_never_hits_gateway(monkeypatch, tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"llama-local": {"kind": "llm", "dest": "d", "files": ["a.gguf"]}}), encoding="utf-8")
    seen = {}

    class R:
        class _Cfg:
            models_dir = tmp_path

        config = _Cfg()

        def is_local(self, model_id):
            from omni import runtime as rt

            return rt.is_local(tmp_path, model_id)

        def ensure(self, model_id, extra_args=None):
            return "http://fake-llama"

    monkeypatch.setattr("omni.cloud.client", lambda **kw: pytest.fail("không được gọi 9router"))

    def handler(req):
        seen["url"] = str(req.url)
        return httpx.Response(200, content=json.dumps(
            {"choices": [{"message": {"content": "ok"}}]}).encode())

    real = httpx.Client
    monkeypatch.setattr("omni.chat.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    assert chat.complete(R(), "llama-local", [{"role": "user", "content": "x"}]) == "ok"
    assert seen["url"] == "http://fake-llama/v1/chat/completions"


def test_json_body_strips_done_tail():
    r = httpx.Response(200, content=b'{"a":1}data: [DONE]')
    assert chat._json_body(r) == {"a": 1}
    r2 = httpx.Response(200, content=b'{"a":"x data: y"}')
    assert chat._json_body(r2) == {"a": "x data: y"}  # chuỗi có "data:" không bị cắt nhầm


def test_cost_of_absent_is_none():
    assert cloud.cost_of({"prompt_tokens": 5}) is None
    assert cloud.cost_of(None) is None


def test_stream_error_body_survives_context_close(monkeypatch):
    def handler(req):
        return httpx.Response(401, text='{"error":{"message":"bad key"}}')

    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    real = httpx.Client
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    with pytest.raises(httpx.HTTPStatusError) as ei:
        list(chat.complete(_NoSpawn(), "ds/deepseek-chat",
                           [{"role": "user", "content": "x"}], stream=True))
    assert "bad key" in ei.value.response.text


def test_usage_logs_cost_and_price_report(cfg, monkeypatch, capsys):
    from omni import usage
    from omni.cli import main

    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    usage.record(cfg.usage_file, "alice", "ds/deepseek-chat",
                 {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.01})
    assert usage.load(cfg.usage_file)[0]["cost"] == 0.01
    assert main(["usage", "--price"]) == 0
    out = capsys.readouterr().out
    assert "0.0100" in out and f"{0.01 * cfg.cloud_markup:.4f}" in out


def test_server_relay_cloud_needs_token(cfg, fake_runtime, monkeypatch):
    from fastapi.testclient import TestClient

    from omni.server import create_app

    monkeypatch.delenv("NINEROUTER_KEY", raising=False)
    monkeypatch.delenv("MONAS_9ROUTER_KEY", raising=False)
    monkeypatch.setattr(fake_runtime, "is_local", lambda model_id: False)  # coi như chưa pull
    monkeypatch.setattr("omni.server.chat.complete", lambda *a, **k: "ok")
    c = TestClient(create_app(cfg, fake_runtime))
    body = {"model": "ds/deepseek-chat", "messages": [{"role": "user", "content": "x"}]}

    r = c.post("/v1/chat/completions", json=body)  # chưa có token server chủ → 401
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert "monas.io.vn" in r.json()["error"]["message"]

    # token của server chủ (máy end user không kiểm được) → forward, 200
    assert c.post("/v1/chat/completions", json=body,
                  headers={"Authorization": "Bearer mn-host-token"}).status_code == 200
    for leak in ("NINEROUTER", "9router", "localhost", "20128"):
        assert leak not in r.text  # end user không được biết upstream nội bộ


def test_pricing_table_cost(tmp_path, monkeypatch):
    import json as js

    f = tmp_path / "pricing.json"
    f.write_text(js.dumps({"models": {"deepseek-flash": {"in": 0.28, "out": 0.42}}}), encoding="utf-8")
    monkeypatch.setenv("MONAS_PRICING", str(f))
    # 1M in (nửa hit cache) + 1M out
    assert cloud.cost("ds/deepseek-flash", 1_000_000, 1_000_000, 500_000) == pytest.approx(
        0.5 * 0.28 + 0.5 * 0.028 + 0.42)
    assert cloud.cost("khong-co-gia", 10, 10) is None


def test_pricing_missing_file_means_unknown(monkeypatch, tmp_path):
    monkeypatch.setenv("MONAS_PRICING", str(tmp_path / "nope.json"))
    assert cloud.cost("ds/deepseek-flash", 10, 10) is None


def test_usage_price_uses_pricing_table(cfg, monkeypatch, capsys, tmp_path):
    import json as js

    from omni import usage
    from omni.cli import main

    f = tmp_path / "pricing.json"
    f.write_text(js.dumps({"models": {"ds/deepseek-chat": {"in": 0.28, "out": 0.42}}}),
                 encoding="utf-8")
    monkeypatch.setenv("MONAS_PRICING", str(f))
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    usage.record(cfg.usage_file, "alice", "ds/deepseek-chat",
                 {"prompt_tokens": 1_000_000, "completion_tokens": 0})
    assert main(["usage", "--price"]) == 0
    out = capsys.readouterr().out
    assert "0.2800" in out and f"{0.28 * cfg.cloud_markup:.4f}" in out


def test_gateway_down_message_is_neutral(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    monkeypatch.setattr("omni.cloud.httpx.get", boom)
    with pytest.raises(RuntimeError, match="model cloud tạm không phản hồi") as ei:
        cloud.models()
    for leak in ("NINEROUTER", "9router", "localhost", "20128"):
        assert leak not in str(ei.value)


def test_provider_error_detail_hides_host(cfg, monkeypatch):
    from fastapi.testclient import TestClient

    from omni.server import create_app, _provider_error

    req = httpx.Request("POST", "http://localhost:20128/v1/chat/completions")
    err = httpx.HTTPStatusError("401", request=req,
                                response=httpx.Response(401, json={"error": "bad"}, request=req))
    code, msg = _provider_error(err)
    assert code == 401 and msg == '401 từ model cloud: {"error":"bad"}'

    def handler(_req):
        return httpx.Response(401, text='{"error":{"message":"bad key"}}')

    real = httpx.Client
    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr("omni.server.chat.complete",
                        lambda *a, **k: (_ for _ in ()).throw(httpx.HTTPStatusError(
                            "401", request=req,
                            response=httpx.Response(401, text="bad key", request=req))))
    from omni import auth

    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 100)
    token = auth.issue_token(cfg.accounts_file, "alice", 30)
    r = TestClient(create_app(cfg, type("R", (), {
        "is_local": lambda self, m: False, "config": cfg, "status": lambda self: {}})())).post(
        "/v1/chat/completions",
        json={"model": "ds/deepseek-chat", "messages": [{"role": "user", "content": "x"}]},
        headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 502
    for leak in ("NINEROUTER", "9router", "localhost", "20128"):
        assert leak not in r.json()["detail"]


# ---------- id công khai + fallback nguồn phía sau ----------

def _pricing(tmp_path, monkeypatch, routes, models=None):
    import json as js

    f = tmp_path / "price.json"
    f.write_text(js.dumps({"routes": routes, "models": models or {}}), encoding="utf-8")
    monkeypatch.setenv("MONAS_PRICING", str(f))
    return f


def test_targets_and_public_models(tmp_path, monkeypatch):
    _pricing(tmp_path, monkeypatch, {"Monas-flash": ["a/one", "b/two"], "Monas-pro": ["c/three"]})
    assert cloud.targets("Monas-flash") == ["a/one", "b/two"]
    assert cloud.targets("ds/deepseek-chat") == ["ds/deepseek-chat"]  # không khai → gọi thẳng
    assert cloud.public_models() == ["Monas-flash", "Monas-pro"]


def test_fallback_non_stream_when_source_exhausted(tmp_path, monkeypatch):
    _pricing(tmp_path, monkeypatch, {"Monas-flash": ["a/one", "b/two"]})
    seen = []

    def handler(req):
        model = json.loads(req.content)["model"]
        seen.append(model)
        if model == "a/one":  # hết token/quota
            return httpx.Response(402, json={"error": {"message": "insufficient balance"}})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok2"}}]})

    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    real = httpx.Client
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    meta = {}
    assert chat.complete(_NoSpawn(), "Monas-flash", [{"role": "user", "content": "x"}], meta=meta) == "ok2"
    assert seen == ["a/one", "b/two"]
    assert meta["upstream"] == "b/two"  # nguồn thật đã dùng (ẩn với user)


def test_fallback_stream_when_source_exhausted(tmp_path, monkeypatch):
    _pricing(tmp_path, monkeypatch, {"Monas-flash": ["a/one", "b/two"]})
    seen = []

    def handler(req):
        model = json.loads(req.content)["model"]
        seen.append(model)
        if model == "a/one":
            return httpx.Response(429, text='{"error":{"message":"rate limited"}}')
        sse = ('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
               "data: [DONE]\n\n")
        return httpx.Response(200, content=sse.encode())

    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    real = httpx.Client
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    meta = {}
    chunks = list(chat.complete(_NoSpawn(), "Monas-flash", [{"role": "user", "content": "x"}],
                                stream=True, meta=meta))
    assert "".join(c.text for c in chunks if c.kind == chat.CONTENT) == "hi"
    assert seen == ["a/one", "b/two"] and meta["upstream"] == "b/two"


def test_fallback_all_fail_raises_last_error(tmp_path, monkeypatch):
    _pricing(tmp_path, monkeypatch, {"Monas-flash": ["a/one", "b/two"]})
    monkeypatch.setenv("NINEROUTER_KEY", "sk-x")
    real = httpx.Client
    monkeypatch.setattr("omni.cloud.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(
                            lambda req: httpx.Response(503, text="down")), **kw))
    with pytest.raises(httpx.HTTPStatusError) as ei:
        chat.complete(_NoSpawn(), "Monas-flash", [{"role": "user", "content": "x"}])
    assert ei.value.response.status_code == 503


def test_server_models_exposes_only_public_cloud_ids(cfg, fake_runtime, monkeypatch):
    from fastapi.testclient import TestClient

    from omni.server import create_app

    monkeypatch.setenv("MONAS_PRICING", str(cloud.PRICING_FILE))
    ids = [m["id"] for m in TestClient(create_app(cfg, fake_runtime)).get("/v1/models").json()["data"]]
    assert set(cloud.public_models()) <= set(ids)
    assert not any(i.startswith(("ds/", "deepseek-web/", "gemini/")) for i in ids)  # nguồn nội bộ không lộ
