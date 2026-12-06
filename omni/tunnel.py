"""Deploy qua cloudflared — quick tunnel (trycloudflare.com) hoặc named tunnel qua token.

Guard: từ chối mở khi chưa có API key (URL public = internet truy cập được).
"""
from __future__ import annotations

import os
import re
import subprocess

from omni import auth
from omni.config import Config

_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def run(cfg: Config, port: int | None = None, token: str | None = None) -> int:
    port = port or cfg.api_port
    if not auth.has_accounts(cfg):
        print("từ chối mở tunnel khi chưa có tài khoản/API key — chạy `mn user add <tên>` trước")
        return 1
    token = token or os.environ.get("MONAS_TUNNEL_TOKEN")
    argv = ["cloudflared", "tunnel", "--no-autoupdate"]
    argv += ["run", "--token", token] if token else ["--url", f"http://127.0.0.1:{port}"]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            m = _URL_RE.search(line)
            if m:
                print(f"\n[monas] public URL: {m.group(0)}  (yêu cầu Authorization: Bearer <key>)", flush=True)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0
