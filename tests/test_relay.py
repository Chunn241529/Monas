"""Máy end user (relay): model cloud đi qua https://monas.io.vn kèm token user, không cần key nội bộ."""

from fastapi.testclient import TestClient

from omni import cloud
from omni.server import create_app


def _relay_env(monkeypatch, url="https://monas.io.vn"):
    for k in ("NINEROUTER_KEY", "MONAS_9ROUTER_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MONAS_CLOUD_URL", url)


def test_relay_mode_uses_cloud_url_and_user_token(monkeypatch):
    _relay_env(monkeypatch)
    assert cloud.mode() == "relay"
    assert cloud.require() == ""  # relay không cần key upstream
    c = cloud.client(token="mn-user-token")
    assert str(c.base_url).rstrip("/") == "https://monas.io.vn"
    assert c.headers["authorization"] == "Bearer mn-user-token"
    assert cloud.api_base() == "https://monas.io.vn"


def test_gateway_mode_keeps_internal_router(monkeypatch):
    monkeypatch.setenv("NINEROUTER_KEY", "sk-internal")
    monkeypatch.setenv("MONAS_9ROUTER", "http://127.0.0.1:20128")
    assert cloud.mode() == "gateway"
    assert cloud.require() == "sk-internal"
    assert cloud.api_base() == "http://127.0.0.1:20128"


def test_server_relay_requires_token_then_forwards(cfg, fake_runtime, monkeypatch):
    _relay_env(monkeypatch)
    monkeypatch.setattr("omni.server.chat.complete", lambda *a, **k: "ok")
    fake_runtime.is_local = lambda m: m == "llama-local"
    c = TestClient(create_app(cfg, fake_runtime))
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 401 and "monas.io.vn" in r.json()["error"]["message"]
    assert c.post("/v1/chat/completions", json=body,
                  headers={"Authorization": "Bearer mn-user-token"}).status_code == 200
    # local vẫn mở, không cần token
    assert c.post("/v1/chat/completions",
                  json={"model": "llama-local", "messages": body["messages"]}).status_code == 200
