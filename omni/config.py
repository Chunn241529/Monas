"""Config + llama-server discovery."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

_LLAMA_CPP_DEFAULT = Path("D:/project/monas/llama.cpp/build/bin/Release/llama-server.exe")
APP_VERSION = "0.1.0"  # bump khi phát hành (ghép với version trong pyproject)


def _app_dir() -> Path:
    """Thư mục gốc của app: dev = gốc repo, bộ cài = cạnh binary (frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_bin() -> Path | None:
    """bin/ cạnh binary (bộ cài) chứa llama-server + ffmpeg. None nếu không có."""
    d = _app_dir() / "bin"
    return d if d.is_dir() else None


def tray_icon_path() -> Path | None:
    """assets/monas.png cho tray/exe icon: frozen = trong bundle, dev = gốc repo."""
    cands = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cands.append(Path(meipass) / "assets" / "monas.png")
    cands.append(_app_dir() / "assets" / "monas.png")
    for p in cands:
        if p.exists():
            return p
    return None


def find_llama_server() -> Path:
    env = os.environ.get("OMNI_LLAMA_SERVER")
    if env and Path(env).exists():
        return Path(env)
    bundled = bundle_bin()
    if bundled:
        exe = bundled / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if exe.exists():
            return exe
    if _LLAMA_CPP_DEFAULT.exists():
        return _LLAMA_CPP_DEFAULT
    which = shutil.which("llama-server")
    if which:
        return Path(which)
    raise FileNotFoundError("không thấy llama-server — set OMNI_LLAMA_SERVER hoặc thêm vào PATH")


def _default_ngl() -> int:
    if not shutil.which("nvidia-smi"):
        return 0
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        return 99 if r.returncode == 0 and "GPU" in r.stdout else 0
    except (OSError, subprocess.TimeoutExpired):
        return 0


@dataclass
class Config:
    api_host: str = "127.0.0.1"
    api_port: int = 8090
    models_dir: Path = field(default_factory=lambda: Path.home() / ".omni" / "models")
    ngl: int = field(default_factory=_default_ngl)
    stt_model: str = "whisper-small"
    default_model: str = "gemma-3-4b"
    ctx_size: int = 0  # 0 = theo model (128K); đặt >0 để ép, vd 1048576
    rope_scale: float = 0.0  # 0 = off; >0 = YaRN extrapolate (vd 8 = ctx×8)
    kv_cache: str = ""  # "" = f16; "q8_0"/"q4_0" — KV quant, bắt buộc cho ctx >256K trên 16GB
    tts_voices: dict = field(default_factory=lambda: {"vi": "vi_VN-vais1000-medium"})
    # --- cloud phase ---
    keys_file: Path = field(default_factory=lambda: Path.home() / ".omni" / "keys.json")  # không tồn tại = local mode
    rate_limit_per_min: int = 60
    default_quota_per_day: int = 1000
    max_upload_mb: int = 256  # chặn nhồi file đầy ổ (mỗi request upload tối đa)

    def voice_name(self, short: str) -> str:
        return self.tts_voices.get(short, short)
