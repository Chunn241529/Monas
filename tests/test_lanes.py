"""Local (GPU, miễn phí) vs cloud (token/tiền) — backend chủ không phục vụ local."""
import json
from dataclasses import replace

from fastapi.testclient import TestClient

from omni import auth
from omni.server import create_app

LOCAL = "llama-local"


def _body(model):
    return {"model": model, "messages": [{"role": "user", "content": "x"}]}


def _pricing(cfg, monkeypatch):
    monkeypatch.setenv("MONAS_PRICING", str(cfg.models_dir.parent / "pricing.json"))
    (cfg.models_dir.parent / "pricing.json").write_text(json.dumps({"routes": {"Monas-flash": ["ds/x"]}}))


def _srv(cfg, fake_runtime, monkeypatch, *, local_serve, local=(LOCAL,)):
    monkeypatch.setenv("NINEROUTER_KEY", "sk-test")
    calls: list[str] = []
    monkeypatch.setattr("omni.server.chat.complete",
                        lambda rt, m, *a, **k: (calls.append(m), "ok")[-1])
    fake_runtime.is_local = lambda m: m in local
    return TestClient(create_app(replace(cfg, local_serve=local_serve), fake_runtime),
                      raise_server_exceptions=False), calls


def _token(cfg, name="u1", quota=10):
    auth.add_user(cfg.accounts_file, name, "password123", quota)
    return auth.issue_token(cfg.accounts_file, name, 1)


def test_local_open_and_free_on_user_machine(cfg, fake_runtime, monkeypatch):
    c, calls = _srv(cfg, fake_runtime, monkeypatch, local_serve=True)
    assert c.post("/v1/chat/completions", json=_body(LOCAL)).status_code == 200  # không token
    assert c.post("/v1/audio/speech", json={"input": "hello"}).status_code != 401  # local không cần token
    assert calls == [LOCAL]


def test_backend_does_not_serve_local(cfg, fake_runtime, monkeypatch):
    _pricing(cfg, monkeypatch)
    c, _ = _srv(cfg, fake_runtime, monkeypatch, local_serve=False)
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert LOCAL not in ids and "Monas-flash" in ids  # chỉ thấy model cloud
    assert c.post("/v1/chat/completions", json=_body(LOCAL)).status_code == 404
    assert c.post("/v1/audio/speech", json={"input": "hello"}).status_code == 404


def test_cloud_needs_login_and_quota(cfg, fake_runtime, monkeypatch):
    _pricing(cfg, monkeypatch)
    c, _ = _srv(cfg, fake_runtime, monkeypatch, local_serve=True)
    assert c.post("/v1/chat/completions", json=_body("Monas-flash")).status_code == 401
    h = {"Authorization": f"Bearer {_token(cfg, quota=1)}"}
    assert c.post("/v1/chat/completions", json=_body("Monas-flash"), headers=h).status_code == 200
    r = c.post("/v1/chat/completions", json=_body("Monas-flash"), headers=h)
    assert r.status_code == 429 and "quota" in r.json()["detail"]
    # local vẫn mở dù hết quota cloud
    assert c.post("/v1/chat/completions", json=_body(LOCAL)).status_code == 200


def test_local_model_cannot_hijack_cloud_id(cfg, fake_runtime, monkeypatch):
    _pricing(cfg, monkeypatch)
    c, _ = _srv(cfg, fake_runtime, monkeypatch, local_serve=True, local=("Monas-flash",))
    # model local trùng tên id cloud: vẫn là làn cloud (cần login), không lách cổng local
    assert c.post("/v1/chat/completions", json=_body("Monas-flash")).status_code == 401
