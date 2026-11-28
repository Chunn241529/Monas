"""Cập nhật app từ GitHub release: so sánh version, tải asset, cài sau khi app tắt."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

GITHUB_REPO = "Chunn241529/Monas"
API_LATEST = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"


def _parse_ver(v: str) -> tuple:
    """'v0.2.0' / '0.2.0' / 'v0.2' -> (0,2,0) để so sánh."""
    parts = re.findall(r"\d+", (v or "").lstrip("vV"))
    return tuple(int(x) for x in parts[:3]) or (0,)


def _safe_name(name: str) -> str:
    """Chỉ giữ basename + ký tự an toàn: chặn path traversal + injection khi đặt tên file tải về."""
    base = Path(name or "monas-update").name
    return re.sub(r"[^\w.\-]", "_", base) or "monas-update"


def _ps_quote(s: str) -> str:
    """Bọc chuỗi trong nháy đơn PowerShell, escape nháy đơn bên trong (chống injection)."""
    return "'" + str(s).replace("'", "''") + "'"


def current_version() -> str:
    from omni.config import APP_VERSION
    return APP_VERSION


def check_update(timeout: float = 15) -> dict:
    """So sánh bản hiện tại với release mới nhất. Trả dict có 'available' + thông tin asset.

    Chọn asset: *-setup.exe trước, rồi *.exe, rồi *.zip.
    """
    from omni.config import APP_VERSION

    try:
        req = urllib.request.Request(API_LATEST, headers={
            "Accept": "application/vnd.github+json", "User-Agent": "monas"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            rel = json.loads(r.read().decode())
    except Exception as e:
        return {"available": False, "current": APP_VERSION, "latest": "",
                "asset_name": None, "asset_url": None, "size": 0, "error": str(e)}
    tag = rel.get("tag_name") or rel.get("name") or ""
    assets = rel.get("assets") or []
    pick = None
    for prefer in ("setup.exe", ".exe", ".zip"):
        for a in assets:
            n = (a.get("name") or "").lower()
            hit = n.endswith("setup.exe") if prefer == "setup.exe" else n.endswith(prefer)
            if hit:
                pick = a
                break
        if pick:
            break
    available = bool(tag and pick) and _parse_ver(tag) > _parse_ver(APP_VERSION)
    return {
        "available": available,
        "current": APP_VERSION,
        "latest": tag,
        "asset_name": _safe_name(pick.get("name")) if pick else None,
        "asset_url": pick.get("browser_download_url") if pick else None,
        "size": pick.get("size") if pick else 0,
        "error": None,
    }


def download(url: str, dest: Path, progress=None) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "monas"})
    dest = Path(dest)
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        read = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            read += len(chunk)
            if progress:
                progress(read, total)
    return dest


def _helper_ps(path: str) -> str:
    """PowerShell chạy SAU khi app thoát: cài setup.exe hoặc tự thay bằng zip rồi chạy lại."""
    pid = os.getpid()
    if path.lower().endswith(".exe"):
        return f"Wait-Process -Id {pid}; Start-Process -FilePath {_ps_quote(path)}"
    appdir = str(Path(sys.executable).resolve().parent)
    staging = str(Path(tempfile.gettempdir()) / "monas-update")
    mn_exe = str(Path(appdir) / "mn.exe")
    return (
        f"Wait-Process -Id {pid}; "
        f"Remove-Item -Recurse -Force {_ps_quote(staging)} -ErrorAction SilentlyContinue; "
        f"Expand-Archive -Force {_ps_quote(path)} {_ps_quote(staging)}; "
        f"$inner = Get-ChildItem {_ps_quote(staging)} -Directory | Select-Object -First 1; "
        f"$src = if ($inner) {{ $inner.FullName }} else {{ {_ps_quote(staging)} }}; "
        f"Copy-Item -Recurse -Force (Join-Path $src '*') {_ps_quote(appdir)}; "
        f"Start-Process {_ps_quote(mn_exe)}"
    )


def apply_update(path) -> bool:
    """Spawn helper detached: chờ app thoát rồi mới cài (tránh đè file đang chạy)."""
    if sys.platform != "win32":
        return False
    ps = _helper_ps(str(path))
    subprocess.Popen(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        close_fds=True,
    )
    return True
