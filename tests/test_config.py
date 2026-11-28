"""Config: tìm llama-server theo thứ tự env → bin/ cạnh binary (bộ cài) → default → PATH."""
from pathlib import Path

from omni import config as config_mod


def test_find_llama_server_prefers_env(tmp_path, monkeypatch):
    fake = tmp_path / "llama-server.exe"
    fake.write_bytes(b"x")
    monkeypatch.setenv("OMNI_LLAMA_SERVER", str(fake))
    assert config_mod.find_llama_server() == fake


def test_find_llama_server_prefers_bundle_bin(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNI_LLAMA_SERVER", raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / ("llama-server.exe" if config_mod.os.name == "nt" else "llama-server")
    exe.write_bytes(b"x")
    monkeypatch.setattr(config_mod, "_app_dir", lambda: tmp_path)
    assert config_mod.find_llama_server() == exe
    assert config_mod.bundle_bin() == bin_dir
