"""Đăng nhập + token + rate limit + quota.

- `accounts.json`: {"users": {name: {pw, quota_per_day, created, disabled}},
  "tokens": {sha256(token): {user, created, expires}}} — mật khẩu scrypt, token chỉ lưu hash.
- `keys.json` (legacy): {sk-...: {user, quota_per_day}} — token tĩnh admin phát, không hết hạn.
- Không file nào = local mode: endpoint local mở; model cloud VẪN bắt buộc đăng nhập
  (server gọi `require_cloud`), vì tiền provider là của server.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

MIN_PASSWORD = 8


class AuthRequired(Exception):
    """Thiếu/sai danh tính → 401 + `WWW-Authenticate: Bearer` (handler trong server)."""


# ---------- mật khẩu ----------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt_hex, want = stored.split("$")
        if algo != "scrypt":
            return False
        h = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2 ** 14, r=8, p=1, dklen=32)
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(h.hex(), want)


_DUMMY = hash_password(secrets.token_urlsafe(16))


def dummy_verify(password: str) -> bool:
    """So sánh giả khi user không tồn tại — giữ thời gian phản hồi như user có thật."""
    verify_password(password, _DUMMY)
    return False


# ---------- accounts.json ----------

def load_accounts(path: Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"users": {}, "tokens": {}}
    raw.setdefault("users", {})
    raw.setdefault("tokens", {})
    return raw


def _save(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)  # best-effort trên Windows
    except OSError:
        pass
    os.replace(tmp, path)


def users(path: Path) -> dict:
    return load_accounts(path)["users"]


def add_user(path: Path, name: str, password: str, quota_per_day: int) -> dict:
    name = name.strip()
    if not name or "/" in name or ":" in name:
        raise ValueError(f"tên user không hợp lệ: {name!r}")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"mật khẩu tối thiểu {MIN_PASSWORD} ký tự")
    acc = load_accounts(path)
    if name in acc["users"]:
        raise RuntimeError(f"user {name!r} đã tồn tại — đổi mật khẩu bằng `mn user passwd {name}`")
    acc["users"][name] = {"pw": hash_password(password), "quota_per_day": int(quota_per_day),
                          "created": int(time.time()), "disabled": False}
    _save(path, acc)
    return acc["users"][name]


def set_password(path: Path, name: str, password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"mật khẩu tối thiểu {MIN_PASSWORD} ký tự")
    acc = load_accounts(path)
    if name not in acc["users"]:
        raise RuntimeError(f"không thấy user {name!r}")
    acc["users"][name]["pw"] = hash_password(password)
    # đổi mật khẩu = thu hồi mọi token cũ của user
    acc["tokens"] = {h: t for h, t in acc["tokens"].items() if t.get("user") != name}
    _save(path, acc)


def remove_user(path: Path, name: str) -> bool:
    acc = load_accounts(path)
    if acc["users"].pop(name, None) is None:
        return False
    acc["tokens"] = {h: t for h, t in acc["tokens"].items() if t.get("user") != name}
    _save(path, acc)
    return True


# ---------- token ----------

def _tok_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(path: Path, name: str, ttl_days: int, label: str = "") -> str:
    acc = load_accounts(path)
    if name not in acc["users"]:
        raise RuntimeError(f"không thấy user {name!r}")
    token = "mn-" + secrets.token_urlsafe(32)
    now = int(time.time())
    acc["tokens"][_tok_hash(token)] = {"user": name, "created": now, "id": secrets.token_hex(4),
                                       "label": str(label)[:60], "expires": now + int(ttl_days) * 86400}
    # dọn token hết hạn cho khỏi phình file
    acc["tokens"] = {h: t for h, t in acc["tokens"].items() if t.get("expires", 0) > now}
    _save(path, acc)
    return token


def list_tokens(path: Path, name: str) -> list[dict]:
    """Token của user — KHÔNG bao giờ trả token gốc (chỉ lưu hash), id = mã rút gọn để thu hồi."""
    out = []
    for h, t in load_accounts(path)["tokens"].items():
        if t.get("user") != name:
            continue
        out.append({"id": t.get("id") or h[:8], "label": t.get("label", ""),
                    "created": t.get("created", 0), "expires": t.get("expires", 0)})
    return sorted(out, key=lambda e: e["created"], reverse=True)


def revoke_token_id(path: Path, name: str, token_id: str) -> bool:
    """Thu hồi theo id hiển thị (khớp id hoặc 8 ký tự đầu hash), chỉ trong token của chính user."""
    acc = load_accounts(path)
    for h, t in list(acc["tokens"].items()):
        if t.get("user") != name:
            continue
        if (t.get("id") or h[:8]) == token_id or h.startswith(token_id):
            del acc["tokens"][h]
            _save(path, acc)
            return True
    return False


def revoke_token(path: Path, token: str) -> bool:
    acc = load_accounts(path)
    if acc["tokens"].pop(_tok_hash(token), None) is None:
        return False
    _save(path, acc)
    return True


def revoke_user_tokens(path: Path, name: str) -> int:
    acc = load_accounts(path)
    before = len(acc["tokens"])
    acc["tokens"] = {h: t for h, t in acc["tokens"].items() if t.get("user") != name}
    if len(acc["tokens"]) != before:
        _save(path, acc)
    return before - len(acc["tokens"])


# ---------- keys.json (legacy, giữ nguyên API cũ) ----------

def load_keys(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def add_key(path: Path, user: str, quota_per_day: int) -> str:
    keys = load_keys(path)
    key = "sk-" + secrets.token_urlsafe(24)
    keys[key] = {"user": user, "quota_per_day": quota_per_day}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    return key


def remove_key(path: Path, user_or_key: str) -> bool:
    keys = load_keys(path)
    drop = [k for k, v in keys.items() if k == user_or_key or v.get("user") == user_or_key]
    for k in drop:
        del keys[k]
    if drop:
        path.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    return bool(drop)


# ---------- danh tính ----------

def token_of(request) -> str:
    h = request.headers.get("authorization", "")
    if h.lower().startswith("bearer "):
        return h[7:].strip()
    return request.headers.get("x-api-key", "")


def identity(cfg, token: str) -> dict | None:
    """token → {"user", "quota_per_day"} | None. accounts trước, keys legacy sau."""
    if not token:
        return None
    acc = load_accounts(cfg.accounts_file)
    t = acc["tokens"].get(_tok_hash(token))
    if t:
        u = acc["users"].get(t.get("user")) or {}
        if u and not u.get("disabled") and t.get("expires", 0) > time.time():
            return {"user": t["user"], "quota_per_day": u.get("quota_per_day", cfg.default_quota_per_day)}
    e = load_keys(cfg.keys_file).get(token)
    if e:
        return {"user": e.get("user") or "user", "quota_per_day": e.get("quota_per_day", cfg.default_quota_per_day)}
    return None


def has_accounts(cfg) -> bool:
    return bool(load_accounts(cfg.accounts_file)["users"] or load_keys(cfg.keys_file))


# ---------- rate limit / quota ----------

class RateLimiter:
    """Fixed window: rate_limit_per_min + quota_per_day, khoá theo user (mọi token dùng chung)."""

    def __init__(self, rate_per_min: int):
        self.rate_per_min = rate_per_min
        self._lock = threading.Lock()
        self._min: dict[str, tuple[int, int]] = {}
        self._day: dict[str, tuple[str, int]] = {}

    def check(self, who: str, quota_per_day: int) -> str | None:
        """None nếu OK, ngược lại 'rate' | 'quota'."""
        with self._lock:
            now_min = int(time.time() // 60)
            ws, cnt = self._min.get(who, (now_min, 0))
            if ws != now_min:
                ws, cnt = now_min, 0
            cnt += 1
            self._min[who] = (ws, cnt)
            if cnt > self.rate_per_min:
                return "rate"
            today = time.strftime("%Y-%m-%d")
            ds, dcnt = self._day.get(who, (today, 0))
            if ds != today:
                ds, dcnt = today, 0
            dcnt += 1
            self._day[who] = (ds, dcnt)
            return "quota" if dcnt > quota_per_day else None


class LoginGuard:
    """Chặn dò mật khẩu: n lần sai / window giây cho mỗi (user|ip)."""

    def __init__(self, max_fails: int = 5, window: int = 300):
        self.max_fails = max_fails
        self.window = window
        self._lock = threading.Lock()
        self._fails: dict[str, list[float]] = {}

    def wait(self, who: str) -> int:
        """0 = được thử; >0 = số giây phải chờ."""
        with self._lock:
            now = time.time()
            hits = [t for t in self._fails.get(who, []) if now - t < self.window]
            self._fails[who] = hits
            if len(hits) < self.max_fails:
                return 0
            return int(hits[0] + self.window - now) + 1

    def fail(self, who: str) -> None:
        with self._lock:
            self._fails.setdefault(who, []).append(time.time())

    def ok(self, who: str) -> None:
        with self._lock:
            self._fails.pop(who, None)


# ---------- middleware ----------

def _challenge(message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "authentication_error", "code": "unauthorized"}},
                        status_code=401, headers={"WWW-Authenticate": 'Bearer realm="monas"'})


class AuthMiddleware(BaseHTTPMiddleware):
    """Chỉ xác định danh tính (nếu client gửi token hợp lệ) và gắn vào request.state.

    KHÔNG chặn route nào: model local luôn mở cho mọi người; route model cloud tự đòi
    danh tính + quota riêng (server._require_cloud)."""

    OPEN = ("/health", "/auth/login")

    def __init__(self, app, cfg):
        super().__init__(app)
        self.cfg = cfg

    async def dispatch(self, request, call_next):
        request.state.identity = None
        request.state.user = "local"
        request.state.token = ""
        if request.url.path in self.OPEN:
            return await call_next(request)
        token = token_of(request)
        request.state.token = token  # relay mode cần token thô (server chủ tự xác thực)
        ident = identity(self.cfg, token)
        if ident:
            request.state.identity = ident
            request.state.user = ident["user"]
        return await call_next(request)


def install(app, cfg) -> bool:
    """Luôn gắn middleware (model cloud cần danh tính kể cả local mode). Trả True khi auth bật."""
    app.add_middleware(AuthMiddleware, cfg=cfg)
    return has_accounts(cfg)
