"""Updater: so sánh version, parse release GitHub, chọn asset, helper cài sau khi app tắt."""
import io
import json

import pytest

from omni import updater


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_parse_ver():
    assert updater._parse_ver("v0.2.0") == (0, 2, 0)
    assert updater._parse_ver("0.1.0") == (0, 1, 0)
    assert updater._parse_ver("v0.2") == (0, 2)
    assert updater._parse_ver("v1.0.0") > updater._parse_ver("0.1.0")
    assert updater._parse_ver("") == (0,)


def _fake_release(monkeypatch, rel):
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda req, timeout=15: FakeResp(json.dumps(rel).encode()))


def test_check_update_prefers_setup_exe(monkeypatch):
    monkeypatch.setattr("omni.config.APP_VERSION", "0.1.0")  # không phụ thuộc version thật
    _fake_release(monkeypatch, {"tag_name": "v0.2.0", "assets": [
        {"name": "monas-0.2.0-win-x64.zip", "browser_download_url": "http://x/zip", "size": 1},
        {"name": "monas-0.2.0-win-x64-setup.exe", "browser_download_url": "http://x/setup", "size": 2},
    ]})
    info = updater.check_update()
    assert info["available"] is True
    assert info["latest"] == "v0.2.0"
    assert info["asset_name"] == "monas-0.2.0-win-x64-setup.exe"
    assert info["asset_url"] == "http://x/setup"
    assert info["error"] is None


def test_check_update_same_version_no_update(monkeypatch):
    monkeypatch.setattr("omni.config.APP_VERSION", "0.1.0")
    _fake_release(monkeypatch, {"tag_name": "v0.1.0", "assets": [
        {"name": "a-setup.exe", "browser_download_url": "u", "size": 1}]})
    assert updater.check_update()["available"] is False


def test_check_update_no_assets(monkeypatch):
    _fake_release(monkeypatch, {"tag_name": "v9.9.9", "assets": []})
    info = updater.check_update()
    assert info["available"] is False  # có bản mới nhưng không có file để tải


def test_check_update_network_error(monkeypatch):
    def boom(req, timeout=15):
        raise OSError("no net")
    monkeypatch.setattr("urllib.request.urlopen", boom)
    info = updater.check_update()
    assert info["available"] is False
    assert "no net" in info["error"]


def test_helper_ps_exe_waits_then_installs():
    ps = updater._helper_ps(r"C:\tmp\monas-setup.exe")
    assert "Wait-Process" in ps
    assert "Start-Process" in ps
    assert "monas-setup.exe" in ps


def test_helper_ps_zip_replaces(monkeypatch):
    monkeypatch.setattr(updater.sys, "executable", r"C:\app\mn.exe")
    ps = updater._helper_ps(r"C:\tmp\monas.zip")
    assert "Expand-Archive" in ps
    assert "monas.zip" in ps
    assert "mn.exe" in ps


def test_apply_update_spawns_powershell(monkeypatch):
    monkeypatch.setattr(updater.sys, "platform", "win32")
    calls = {}
    monkeypatch.setattr(updater.subprocess, "Popen", lambda *a, **k: calls.update(args=a, kw=k))
    assert updater.apply_update(r"C:\tmp\x.exe") is True
    assert calls["args"][0][0] == "powershell"
    assert "Wait-Process" in calls["args"][0][-1]


def test_apply_update_non_windows(monkeypatch):
    monkeypatch.setattr(updater.sys, "platform", "linux")
    assert updater.apply_update("/tmp/x") is False


def test_safe_name_blocks_traversal_and_injection():
    assert updater._safe_name("../../evil.exe") == "evil.exe"
    assert updater._safe_name("x/y/z.exe") == "z.exe"
    assert "/" not in updater._safe_name("a/b.exe")
    assert updater._safe_name("a';calc;.exe") == "a__calc_.exe"
    assert updater._safe_name("") == "monas-update"


def test_ps_quote_escapes_quotes():
    assert updater._ps_quote("a'b") == "'a''b'"
    assert updater._ps_quote("plain") == "'plain'"


def test_helper_ps_escapes_quotes_in_path():
    ps = updater._helper_ps(r"C:\x\a'b.exe")
    assert "a''b" in ps  # nháy đơn đã escape, không breakout được



def test_refresh_downloads_and_pending_roundtrip(monkeypatch, tmp_path):
    import sys
    from pathlib import Path

    info = {"available": True, "current": "0.1.0", "latest": "v9.9.9", "asset_name": "monas-9.9.9-setup.exe",
            "asset_url": "http://x/setup", "size": 3, "error": None}
    monkeypatch.setattr(updater, "check_update", lambda timeout=15: dict(info))
    monkeypatch.setattr(updater, "download",
                        lambda url, dest, progress=None: Path(dest).write_bytes(b"x") and Path(dest))
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    st = updater.refresh()
    assert st.get("ready"), st
    p = updater.pending()
    assert p and p["latest"] == "v9.9.9" and Path(p["path"]).is_file()


def test_refresh_clears_pending_when_up_to_date(monkeypatch):
    monkeypatch.setattr(updater, "check_update",
                        lambda timeout=15: {"available": False, "current": "0.1.0", "latest": "v0.1.0",
                                           "asset_name": None, "asset_url": None, "size": 0, "error": None})
    st = updater.refresh()
    assert not st.get("ready") and updater.pending() is None
