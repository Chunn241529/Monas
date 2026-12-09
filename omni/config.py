"""Config + llama-server discovery."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

DIST_NAME = "monas-ai"  # tên trên PyPI — `pip install -U monas-ai`
APP_VERSION = "0.2.0"  # nguồn duy nhất: hatch đọc biến này cho version wheel


def load_env() -> None:
    """Nạp key provider từ .env của SERVER (không phải của end-user).

    Thứ tự: $MONAS_ENV_FILE → ~/.omni/.env → .env cạnh app → .env ở thư mục hiện tại.
    Env thật (systemd/docker/setx) luôn thắng file — file chỉ điền chỗ trống.
    """
    candidates = [os.environ.get("MONAS_ENV_FILE", ""), str(Path.home() / ".omni" / ".env"),
                  str(_app_dir() / ".env"), str(Path.cwd() / ".env")]
    for name in candidates:
        p = Path(name)
        if not name or not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _app_dir() -> Path:
    """Thư mục gốc của app: dev = gốc repo, bộ cài = cạnh binary (frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_bin() -> Path | None:
    """Thư mục chứa binary đi kèm: bin/ cạnh app (bộ cài) → ~/.omni/bin (bản pip). None nếu không có."""
    d = _app_dir() / "bin"
    if d.is_dir():
        return d
    home_bin = Path.home() / ".omni" / "bin"
    return home_bin if home_bin.is_dir() else None


def tray_icon_path() -> Path | None:
    """assets/monas.png cho tray/exe icon: bundle PyInstaller → package (pip) → gốc repo."""
    cands = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cands.append(Path(meipass) / "assets" / "monas.png")
    cands.append(_app_dir() / "assets" / "monas.png")
    cands.append(Path(__file__).with_name("assets") / "monas.png")
    for p in cands:
        if p.exists():
            return p
    return None


def web_url() -> str:
    """URL web tài khoản (service Rust `webd`); server Python redirect `/` sang đây."""
    return os.environ.get("MONAS_WEB_URL", "http://127.0.0.1:8095").rstrip("/")


def find_webd() -> Path | None:
    """Binary webd (axum): env → bin/ cạnh app → bản dev webd/target/release → PATH."""
    env = os.environ.get("MONAS_WEBD")
    if env and Path(env).exists():
        return Path(env)
    exe = "webd.exe" if os.name == "nt" else "webd"
    b = bundle_bin()
    if b and (b / exe).exists():
        return b / exe
    dev = _app_dir() / "webd" / "target" / "release" / exe
    if dev.exists():
        return dev
    which = shutil.which("webd")
    return Path(which) if which else None


def find_llama_server() -> Path:
    env = os.environ.get("OMNI_LLAMA_SERVER")
    if env and Path(env).exists():
        return Path(env)
    bundled = bundle_bin()
    if bundled:
        exe = bundled / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if exe.exists():
            return exe
    which = shutil.which("llama-server")
    if which:
        return Path(which)
    raise FileNotFoundError("không thấy llama-server — set OMNI_LLAMA_SERVER, "
                            "đặt vào ~/.omni/bin, hoặc thêm vào PATH")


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
    embed_model: str = "qwen3-embed"  # mặc định cho /v1/embeddings
    ctx_size: int = 0  # 0 = theo model (128K); đặt >0 để ép, vd 1048576
    rope_scale: float = 0.0  # 0 = off; >0 = YaRN extrapolate (vd 8 = ctx×8)
    kv_cache: str = ""  # "" = f16; "q8_0"/"q4_0" — KV quant, bắt buộc cho ctx >256K trên 16GB
    tts_voices: dict = field(default_factory=lambda: {"vi": "vi_VN-vais1000-medium"})
    # --- cloud phase ---
    keys_file: Path = field(default_factory=lambda: Path.home() / ".omni" / "keys.json")  # legacy, không tồn tại = ok
    accounts_file: Path = field(default_factory=lambda: Path.home() / ".omni" / "accounts.json")  # user + token hash
    token_ttl_days: int = 30  # token đăng nhập hết hạn sau n ngày
    login_max_fails: int = 5  # sai mật khẩu n lần / login_window_sec → 429
    login_window_sec: int = 300
    usage_file: Path = field(default_factory=lambda: Path.home() / ".omni" / "usage.jsonl")  # log token để tính giá
    rate_limit_per_min: int = 60
    cloud_markup: float = field(default_factory=lambda: float(os.environ.get("MONAS_MARKUP", "1.25")))
    # ^ bán lại model cloud = giá gốc × hệ số; đổi nhanh bằng env MONAS_MARKUP
    default_quota_per_day: int = 1000
    register_quota_per_day: int = field(default_factory=lambda: int(os.environ.get("MONAS_REGISTER_QUOTA", "100")))
    # ^ quota cloud cấp cho user tự đăng ký; public deploy nên MONAS_REGISTER_QUOTA=0 (admin nạp tay)
    # --- tách làn local (GPU server) khỏi cloud (tiền provider) ---
    local_serve: bool = field(default_factory=lambda: os.environ.get("MONAS_LOCAL_SERVE", "1") != "0")
    # ^ 1 = bản cài end-user: chạy model local trên máy (mở, miễn phí, không token).
    #   0 = backend chủ: chỉ cloud + billing + thông tin, không đụng GPU
    local_concurrency: int = field(default_factory=lambda: int(os.environ.get("MONAS_LOCAL_CONCURRENCY", "1")))
    local_wait_sec: int = field(default_factory=lambda: int(os.environ.get("MONAS_LOCAL_WAIT", "120")))
    # ^ trần suy luận local đồng thời + thời gian chờ slot trước khi trả 503
    update_auto: bool = field(default_factory=lambda: os.environ.get("MONAS_UPDATE", "1") != "0")
    update_hours: float = field(default_factory=lambda: float(os.environ.get("MONAS_UPDATE_HOURS", "6")))
    # ^ tự kiểm tra + tải bản mới chạy nền (áp dụng lúc khởi động kế tiếp)
    max_upload_mb: int = 256  # chặn nhồi file đầy ổ (mỗi request upload tối đa)

    def voice_name(self, short: str) -> str:
        return self.tts_voices.get(short, short)
