"""API key auth + rate limit + quota — BẮT BUỘC trước khi bind 0.0.0.0 / mở tunnel.

keys.json: {"sk-...": {"user": "alice", "quota_per_day": 500}} — file không tồn tại = local mode (không auth).
Yêu cầu: `Authorization: Bearer <key>` hoặc `X-API-Key: <key>`.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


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


class RateLimiter:
    """Fixed window per key: rate_limit_per_min + quota_per_day.

    ponytail: counter in-memory — đủ cho 1 process; nhiều worker thì chuyển sang sqlite.
    """

    def __init__(self, rate_per_min: int):
        self.rate_per_min = rate_per_min
        self._lock = threading.Lock()
        self._min: dict[str, tuple[int, int]] = {}  # key -> (window_start, count)
        self._day: dict[str, tuple[str, int]] = {}  # key -> (YYYY-MM-DD, count)

    def check(self, key: str, quota_per_day: int) -> str | None:
        """None nếu OK, ngược lại 'rate' | 'quota'."""
        with self._lock:
            now_min = int(time.time() // 60)
            ws, cnt = self._min.get(key, (now_min, 0))
            if ws != now_min:
                ws, cnt = now_min, 0
            cnt += 1
            self._min[key] = (ws, cnt)
            if cnt > self.rate_per_min:
                return "rate"
            today = time.strftime("%Y-%m-%d")
            ds, dcnt = self._day.get(key, (today, 0))
            if ds != today:
                ds, dcnt = today, 0
            dcnt += 1
            self._day[key] = (ds, dcnt)
            if dcnt > quota_per_day:
                return "quota"
            return None


class AuthMiddleware(BaseHTTPMiddleware):
    """401 thiếu/sai key; 429 vượt rate limit hoặc quota. /health miễn auth."""

    def __init__(self, app, keys_file: Path, rate_per_min: int, default_quota: int):
        super().__init__(app)
        self.keys_file = keys_file
        self.default_quota = default_quota
        self.limiter = RateLimiter(rate_per_min)

    async def dispatch(self, request, call_next):
        if request.url.path == "/health":
            return await call_next(request)
        keys = load_keys(self.keys_file)  # đọc lại mỗi request → key add/rm có hiệu lực ngay
        auth = request.headers.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        entry = keys.get(key)
        if not entry:
            return JSONResponse({"error": {"message": "missing or invalid API key"}}, status_code=401)
        why = self.limiter.check(key, entry.get("quota_per_day", self.default_quota))
        if why == "rate":
            return JSONResponse({"error": {"message": "rate limit exceeded"}},
                                status_code=429, headers={"Retry-After": "60"})
        if why == "quota":
            return JSONResponse({"error": {"message": "daily quota exceeded"}}, status_code=429)
        return await call_next(request)


def install(app, cfg) -> bool:
    """Gắn middleware nếu có key. Trả về True khi auth đang bật."""
    if not load_keys(cfg.keys_file):
        return False
    app.add_middleware(AuthMiddleware, keys_file=cfg.keys_file,
                       rate_per_min=cfg.rate_limit_per_min, default_quota=cfg.default_quota_per_day)
    return True
