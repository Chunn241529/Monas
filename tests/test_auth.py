"""Auth + rate limit + quota (cloud phase). Fake TestClient; không model weights."""
import json

import httpx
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


def cloud_client(cfg, fake_runtime, monkeypatch, local=()):
    """Runtime giả: `local` là model có trên máy; còn lại đi cloud (cần đăng nhập)."""
    monkeypatch.setenv("NINEROUTER_KEY", "sk-test")
    monkeypatch.setattr("omni.server.chat.complete", lambda *a, **k: "ok")
    fake_runtime.is_local = lambda m: m in local
    return TestClient(create_app(cfg, fake_runtime))


def test_local_mode_no_auth(cfg, fake_runtime):
    r = client(cfg, fake_runtime).get("/v1/models")
    assert r.status_code == 200


def test_keys_are_identity_for_cloud_not_a_global_gate(cfg, fake_runtime, monkeypatch):
    _write_keys(cfg, GOOD)
    c = cloud_client(cfg, fake_runtime, monkeypatch, local=("local-model",))
    assert c.get("/v1/models").status_code == 200  # local luôn mở, kể cả khi đã có key
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 401
    assert c.post("/v1/chat/completions", json=body,
                  headers={"Authorization": "Bearer sk-bad"}).status_code == 401
    assert c.post("/v1/chat/completions", json=body,
                  headers={"Authorization": "Bearer sk-good"}).status_code == 200
    assert c.post("/v1/chat/completions", json=body,
                  headers={"X-API-Key": "sk-good"}).status_code == 200
    # model local: ẩn danh vẫn 200 dù có key
    local = {"model": "local-model", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=local).status_code == 200


def test_health_open_but_hidden_when_auth(cfg, fake_runtime):
    _write_keys(cfg, GOOD)
    r = client(cfg, fake_runtime).get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and set(j) == {"status", "update"}  # không lộ pid/base_url
    assert j["update"]["available"] is False


def test_rate_limit_cloud_only(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.auth.time", FakeTime)
    cfg.rate_limit_per_min = 2
    _write_keys(cfg, GOOD)
    c = cloud_client(cfg, fake_runtime, monkeypatch, local=("local-model",))
    h = {"Authorization": "Bearer sk-good"}
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=body, headers=h).status_code == 200
    assert c.post("/v1/chat/completions", json=body, headers=h).status_code == 200
    r = c.post("/v1/chat/completions", json=body, headers=h)
    assert r.status_code == 429 and r.headers.get("retry-after") == "60"
    # local không bị đếm
    local = {"model": "local-model", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=local).status_code == 200


def test_quota_per_day(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.auth.time", FakeTime)
    _write_keys(cfg, {"sk-q": {"user": "bob", "quota_per_day": 1}})
    c = cloud_client(cfg, fake_runtime, monkeypatch)
    h = {"Authorization": "Bearer sk-q"}
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=body, headers=h).status_code == 200
    r = c.post("/v1/chat/completions", json=body, headers=h)
    assert r.status_code == 429 and "quota" in r.json()["detail"]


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


# ---------- tài khoản + token (model cloud bắt buộc đăng nhập) ----------

def _app(cfg, fake_runtime, local=("local-model",)):
    monkeypatch_rt = fake_runtime
    monkeypatch_rt.is_local = lambda m: m in local
    return TestClient(create_app(cfg, monkeypatch_rt))


def test_cloud_model_requires_login_even_local_mode(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.server.chat.complete", lambda *a, **k: "ok")
    monkeypatch.setenv("NINEROUTER_KEY", "sk-test")  # server có key gateway; thiếu chỉ khi test khác
    c = _app(cfg, fake_runtime)
    assert c.get("/v1/models").status_code == 200  # local mode: route thường vẫn mở
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert "Bearer" in r.headers["www-authenticate"]

    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 100)
    token = auth.issue_token(cfg.accounts_file, "alice", 30)
    r = c.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    # local LUÔN mở: có tài khoản hay không, ẩn danh vẫn dùng được
    r = c.post("/v1/chat/completions",
               json={"model": "local-model", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    r = c.post("/v1/chat/completions",
               json={"model": "local-model", "messages": [{"role": "user", "content": "x"}]},
               headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200


def test_login_issues_token(cfg, fake_runtime):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 42)
    c = _app(cfg, fake_runtime)
    r = c.post("/auth/login", json={"username": "alice", "password": "matkhau123"})
    assert r.status_code == 200
    tok = r.json()
    assert tok["token_type"] == "bearer" and tok["access_token"].startswith("mn-")
    assert tok["expires_in"] == cfg.token_ttl_days * 86400
    assert tok["user"] == {"name": "alice", "quota_per_day": 42}
    assert c.get("/auth/me", headers={"Authorization": f"Bearer {tok['access_token']}"}).json() == \
        {"user": "alice", "quota_per_day": 42}


def test_login_wrong_password_and_no_enumeration(cfg, fake_runtime):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    c = _app(cfg, fake_runtime)
    r1 = c.post("/auth/login", json={"username": "alice", "password": "sai-mat-khau"})
    r2 = c.post("/auth/login", json={"username": "khong-ton-tai", "password": "gi-cung-vay"})
    assert r1.status_code == r2.status_code == 401
    assert r1.json()["error"]["message"] == r2.json()["error"]["message"]


def test_login_brute_force_limited(cfg, fake_runtime):
    cfg.login_max_fails, cfg.login_window_sec = 3, 300
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    c = _app(cfg, fake_runtime)
    for _ in range(3):
        assert c.post("/auth/login", json={"username": "alice", "password": "x"}).status_code == 401
    r = c.post("/auth/login", json={"username": "alice", "password": "x"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0


def test_login_ip_guard_blocks_username_rotation(cfg, fake_runtime):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    c = _app(cfg, fake_runtime)
    codes = []
    for i in range(21):  # xoay username, cùng IP
        codes.append(c.post("/auth/login", json={"username": f"u{i}", "password": "x"}).status_code)
    assert codes[:20] == [401] * 20 and codes[20] == 429


def test_expired_and_revoked_token_rejected(cfg, fake_runtime):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    token = auth.issue_token(cfg.accounts_file, "alice", 1)
    acc = auth.load_accounts(cfg.accounts_file)
    for t in acc["tokens"].values():
        t["expires"] = 1  # quá khứ
    cfg.accounts_file.write_text(json.dumps(acc), encoding="utf-8")
    c = _app(cfg, fake_runtime)
    assert c.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401

    token2 = auth.issue_token(cfg.accounts_file, "alice", 30)
    assert c.get("/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 200
    assert c.post("/auth/logout", headers={"Authorization": f"Bearer {token2}"}).status_code == 200
    assert c.get("/auth/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 401


def test_password_change_and_rm_revoke_tokens(cfg):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    t1 = auth.issue_token(cfg.accounts_file, "alice", 30)
    auth.set_password(cfg.accounts_file, "alice", "matkhau456")
    assert auth.load_accounts(cfg.accounts_file)["tokens"] == {}
    assert auth.identity(_Cfg(cfg), t1) is None
    assert auth.identity(_Cfg(cfg), auth.issue_token(cfg.accounts_file, "alice", 30))["user"] == "alice"
    assert auth.remove_user(cfg.accounts_file, "alice") is True
    assert auth.load_accounts(cfg.accounts_file)["tokens"] == {}
    assert auth.remove_user(cfg.accounts_file, "alice") is False


class _Cfg:
    def __init__(self, cfg):
        self.accounts_file, self.keys_file = cfg.accounts_file, cfg.keys_file
        self.default_quota_per_day = cfg.default_quota_per_day


def test_secrets_not_stored_in_plaintext(cfg):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    token = auth.issue_token(cfg.accounts_file, "alice", 30)
    raw = cfg.accounts_file.read_text(encoding="utf-8")
    assert "matkhau123" not in raw and token not in raw
    stored = auth.load_accounts(cfg.accounts_file)["users"]["alice"]["pw"]
    assert stored.startswith("scrypt$") and auth.verify_password("matkhau123", stored)
    assert not auth.verify_password("sai", stored)


def test_quota_shared_across_tokens(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.auth.time", FakeTime)
    auth.add_user(cfg.accounts_file, "bob", "matkhau123", 1)
    t1 = auth.issue_token(cfg.accounts_file, "bob", 30)
    t2 = auth.issue_token(cfg.accounts_file, "bob", 30)
    c = cloud_client(cfg, fake_runtime, monkeypatch)
    body = {"model": "Monas-flash", "messages": [{"role": "user", "content": "x"}]}
    assert c.post("/v1/chat/completions", json=body,
                  headers={"Authorization": f"Bearer {t1}"}).status_code == 200
    r = c.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {t2}"})
    assert r.status_code == 429 and "quota" in r.json()["detail"]


def test_cli_user_add_list_passwd_rm(cfg, monkeypatch, capsys):
    from omni.cli import main

    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    assert main(["user", "add", "alice", "--password", "matkhau123", "--quota", "7"]) == 0
    assert "alice" in capsys.readouterr().out
    assert main(["user", "add", "alice", "--password", "matkhau123"]) == 1  # trùng tên
    assert main(["user", "list"]) == 0
    assert "quota=7/ngày" in capsys.readouterr().out
    token = auth.issue_token(cfg.accounts_file, "alice", 30)
    assert main(["user", "passwd", "alice", "--password", "matkhau456"]) == 0
    assert auth.identity(_Cfg(cfg), token) is None  # đổi mật khẩu thu hồi token
    assert main(["user", "rm", "alice"]) == 0
    assert auth.users(cfg.accounts_file) == {}
    assert main(["user", "rm", "alice"]) == 1


def test_cli_login_prints_token(cfg, monkeypatch, capsys):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured.update(url=url, body=json)
        return httpx.Response(200, json={"access_token": "mn-test", "token_type": "bearer",
                                        "expires_in": 86400, "user": {"name": json["username"],
                                                                      "quota_per_day": 10}})

    monkeypatch.setattr("omni.cli.httpx.post", fake_post)
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    from omni.cli import main

    assert main(["login", "-u", "alice", "--password", "matkhau123", "--url", "http://srv:8090"]) == 0
    out = capsys.readouterr().out
    assert "mn-test" in out and "alice" in out
    assert captured == {"url": "http://srv:8090/auth/login",
                        "body": {"username": "alice", "password": "matkhau123"}}


def test_cli_login_bad_credentials(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.httpx.post", lambda *a, **k: httpx.Response(
        401, json={"error": {"message": "tên đăng nhập hoặc mật khẩu không đúng"}}))
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    from omni.cli import main

    assert main(["login", "-u", "alice", "--password", "sai"]) == 1
    assert "401" in capsys.readouterr().out


# ---------- web: đăng ký, quản lý token, usage, trang login ----------

def test_register_creates_account_and_token(cfg, fake_runtime, monkeypatch):
    monkeypatch.delenv("MONAS_REGISTER_CODE", raising=False)
    c = client(cfg, fake_runtime)
    r = c.post("/auth/register", json={"username": "newbie", "password": "matkhau123"})
    assert r.status_code == 200
    j = r.json()
    assert j["user"] == {"name": "newbie", "quota_per_day": cfg.register_quota_per_day}
    me = c.get("/auth/me", headers={"Authorization": f"Bearer {j['access_token']}"}).json()
    assert me["user"] == "newbie"
    assert c.post("/auth/register", json={"username": "newbie", "password": "matkhau123"}).status_code == 400


def test_register_invite_code(cfg, fake_runtime, monkeypatch):
    monkeypatch.setenv("MONAS_REGISTER_CODE", "abc123")
    c = client(cfg, fake_runtime)
    assert c.post("/auth/register", json={"username": "u1", "password": "matkhau123"}).status_code == 403
    assert c.post("/auth/register",
                  json={"username": "u1", "password": "matkhau123", "code": "sai"}).status_code == 403
    assert c.post("/auth/register",
                  json={"username": "u1", "password": "matkhau123", "code": "abc123"}).status_code == 200
    monkeypatch.delenv("MONAS_REGISTER_CODE")


def test_tokens_crud(cfg, fake_runtime):
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    t = auth.issue_token(cfg.accounts_file, "alice", 30)
    c = client(cfg, fake_runtime)
    H = {"Authorization": f"Bearer {t}"}
    r = c.post("/auth/tokens", json={"label": "laptop"}, headers=H)
    assert r.status_code == 200 and r.json()["access_token"].startswith("mn-")
    lst = c.get("/auth/tokens", headers=H).json()["tokens"]
    assert len(lst) == 2 and {x["label"] for x in lst} == {"", "laptop"}
    assert all("access_token" not in x for x in lst)  # không bao giờ trả token gốc
    tid = next(x["id"] for x in lst if x["label"] == "laptop")
    assert c.delete(f"/auth/tokens/{tid}", headers=H).status_code == 200
    assert len(c.get("/auth/tokens", headers=H).json()["tokens"]) == 1
    assert c.delete("/auth/tokens/khongco", headers=H).status_code == 404


def test_usage_endpoint_prices_cloud(cfg, fake_runtime, monkeypatch):
    from omni import cloud, usage

    monkeypatch.setenv("MONAS_PRICING", str(cloud.PRICING_FILE))
    auth.add_user(cfg.accounts_file, "alice", "matkhau123", 10)
    t = auth.issue_token(cfg.accounts_file, "alice", 30)
    usage.record(cfg.usage_file, "alice", "Monas-flash",
                 {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000})
    r = client(cfg, fake_runtime).get("/auth/usage?days=7", headers={"Authorization": f"Bearer {t}"})
    assert r.status_code == 200
    row = r.json()["rows"][0]
    assert (row["model"], row["requests"], row["prompt"]) == ("Monas-flash", 1, 1_000_000)
    assert row["cost"] == pytest.approx(0.30 + 1.20, rel=1e-6)  # giá gốc (buy) theo bảng giá
    assert row["price"] == pytest.approx((0.30 + 1.20) * 1.3333, rel=1e-4)  # giá bán


def test_web_is_separate_service(cfg, fake_runtime, monkeypatch):
    """UI tài khoản là service Rust (webd); Python chỉ redirect sang đó."""
    monkeypatch.setenv("MONAS_WEB_URL", "http://127.0.0.1:8095")
    c = client(cfg, fake_runtime)
    for path in ("/", "/login"):
        r = c.get(path, follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "http://127.0.0.1:8095"
    monkeypatch.setenv("MONAS_WEB_URL", "https://acc.example.com/")
    r = c.get("/", follow_redirects=False)
    assert r.headers["location"] == "https://acc.example.com"  # bỏ "/" cuối
