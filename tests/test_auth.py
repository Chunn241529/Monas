"""Auth + rate limit + quota (cloud phase). Fake TestClient; không model weights."""
import json

import pytest
from fastapi.testclient import TestClient

from omni import auth
from omni.server import create_app


def _write_keys(cfg, keys):
    cfg.keys_file.write_text(json.dumps(keys), encoding="utf-8")


GOOD = {"sk-good": {"user": "alice", "quota_per_day": 10}}


class FakeTime:
    """Clock đứng yên — test rate limit/quota không flake ở ranh giới phút/ngày."""

    @staticmethod
    def time():
        return 1000.0

    @staticmethod
    def strftime(fmt):
        return "2026-01-01"


def client(cfg, fake_runtime):
    return TestClient(create_app(cfg, fake_runtime))


def test_local_mode_no_auth(cfg, fake_runtime):
    r = client(cfg, fake_runtime).get("/v1/models")
    assert r.status_code == 200


def test_auth_requires_key(cfg, fake_runtime):
    _write_keys(cfg, GOOD)
    c = client(cfg, fake_runtime)
    assert c.get("/v1/models").status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer sk-bad"}).status_code == 401
    r = c.get("/v1/models", headers={"Authorization": "Bearer sk-good"})
    assert r.status_code == 200
    assert c.get("/v1/models", headers={"X-API-Key": "sk-good"}).status_code == 200


def test_health_open_but_hidden_when_auth(cfg, fake_runtime):
    _write_keys(cfg, GOOD)
    r = client(cfg, fake_runtime).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}  # không lộ pid/base_url


def test_rate_limit(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.auth.time", FakeTime)
    cfg.rate_limit_per_min = 2
    _write_keys(cfg, GOOD)
    c = client(cfg, fake_runtime)
    h = {"Authorization": "Bearer sk-good"}
    assert c.get("/v1/models", headers=h).status_code == 200
    assert c.get("/v1/models", headers=h).status_code == 200
    r = c.get("/v1/models", headers=h)
    assert r.status_code == 429
    assert r.headers.get("retry-after") == "60"


def test_quota_per_day(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.auth.time", FakeTime)
    _write_keys(cfg, {"sk-q": {"user": "bob", "quota_per_day": 1}})
    c = client(cfg, fake_runtime)
    h = {"Authorization": "Bearer sk-q"}
    assert c.get("/v1/models", headers=h).status_code == 200
    r = c.get("/v1/models", headers=h)
    assert r.status_code == 429
    assert "quota" in r.json()["error"]["message"]


def test_key_add_list_rm(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    from omni.cli import main

    assert main(["key", "add", "alice", "--quota", "5"]) == 0
    out = capsys.readouterr().out
    key = out.strip().splitlines()[-1]
    assert key.startswith("sk-")
    keys = auth.load_keys(cfg.keys_file)
    assert keys[key] == {"user": "alice", "quota_per_day": 5}

    assert main(["key", "list"]) == 0
    assert "alice" in capsys.readouterr().out

    assert main(["key", "rm", "alice"]) == 0
    assert auth.load_keys(cfg.keys_file) == {}
    assert main(["key", "rm", "alice"]) == 1  # đã xóa rồi


def test_serve_refuses_public_bind_without_keys(cfg, monkeypatch):
    from omni import server

    with pytest.raises(SystemExit, match="API key"):
        server.main(cfg, port=8099, host="0.0.0.0")


def test_serve_public_bind_with_keys(cfg, monkeypatch):
    _write_keys(cfg, GOOD)
    called = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port: called.update(host=host, port=port))
    from omni import server

    server.main(cfg, port=8099, host="0.0.0.0")
    assert called == {"host": "0.0.0.0", "port": 8099}


def test_tunnel_refuses_without_keys(cfg, monkeypatch):
    from omni import tunnel

    assert tunnel.run(cfg) == 1
