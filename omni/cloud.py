"""9router gateway — MỌI model trả tiền đi qua đây (OpenAI-compatible, mặc định http://localhost:20128).

- Key: env `NINEROUTER_KEY` (server-side .env; `MONAS_9ROUTER_KEY` là alias).
- URL: env `MONAS_9ROUTER` nếu gateway chạy máy/port khác.
- Model đã `mn pull` về máy chạy llama-server; mọi model khác đẩy sang 9router.
- Giá: `pricing.json` (USD/1M token, admin tự điền theo hoá đơn 9router). 9router KHÔNG trả
  cost cho model trả tiền (chỉ combo free có cost=0), nên không đoán giá từ DB của nó —
  DB đó ghi token phía provider và trộn traffic của mọi app dùng chung gateway.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

DEFAULT_URL = "http://localhost:20128"
DEFAULT_CLOUD_URL = "https://monas.io.vn"  # server chủ: web + /v1 công khai qua tunnel
PRICING_FILE = Path(__file__).with_name("pricing.json")


def _data_file(name: str) -> Path:
    """File dữ liệu (pricing.json) — chạy dev lẫn bộ cài PyInstaller (datas → _internal/omni)."""
    env = os.environ.get("MONAS_PRICING") if name == "pricing.json" else None
    if env:
        return Path(env)
    here = Path(__file__).with_name(name)
    cands = [here]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / "omni" / name)
    if getattr(sys, "frozen", False):
        cands.append(Path(sys.executable).resolve().parent / "omni" / name)
    for p in cands:
        if p.exists():
            return p
    return here
def client_file() -> Path:
    """Token server chủ của `mn login` — tính mỗi lần gọi (test đổi HOME được)."""
    return Path.home() / ".omni" / "client.json"


def base_url() -> str:
    return os.environ.get("MONAS_9ROUTER", DEFAULT_URL).rstrip("/")


def cloud_url() -> str:
    return os.environ.get("MONAS_CLOUD_URL", DEFAULT_CLOUD_URL).rstrip("/")


def _key() -> str:
    return (os.environ.get("NINEROUTER_KEY") or os.environ.get("MONAS_9ROUTER_KEY") or "").strip()


def mode() -> str:
    """'gateway' = máy chủ (có key upstream, gọi thẳng 9router)
    'relay'  = máy end user (không có key → chuyển tiếp request lên MONAS_CLOUD_URL kèm token user)."""
    return "gateway" if _key() else "relay"


def api_base() -> str:
    """Base URL cho làn cloud ở chế độ hiện tại."""
    return base_url() if mode() == "gateway" else cloud_url()


def client_token() -> str:
    """Token server chủ đã lưu bằng `mn login` (máy end user); không có → ""."""
    try:
        return str(json.loads(client_file().read_text(encoding="utf-8")).get("token") or "")
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return ""


def require() -> str:
    if mode() == "relay":
        return ""  # xác thực + quota do server chủ lo (token user đi kèm request)
    key = _key()
    if not key:
        # text này đi thẳng tới end user (CLI + detail 400) — không nêu tên upstream/key nội bộ
        raise RuntimeError("model cloud chưa được cấu hình trên server — liên hệ admin để bật")
    return key


def client(timeout: float = 600, token: str | None = None) -> httpx.Client:
    """gateway: base 9router + key server. relay: base server chủ + token của user."""
    if mode() == "relay":
        tok = (token if token is not None else client_token()).strip()
        return httpx.Client(timeout=timeout, base_url=cloud_url(),
                            headers={"Authorization": f"Bearer {tok}"} if tok else {})
    return httpx.Client(timeout=timeout, base_url=base_url(),
                        headers={"Authorization": f"Bearer {require()}"})


def models() -> list[dict]:
    """Model 9router đang phục vụ (cho `mn list`); lỗi mạng → RuntimeError gọn."""
    try:
        r = httpx.get(f"{base_url()}/v1/models", timeout=5)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise RuntimeError(f"dịch vụ model cloud tạm không phản hồi ({type(e).__name__}) — "
                           f"báo admin kiểm tra gateway") from e
    return r.json().get("data", [])


def cost_of(usage: dict | None) -> float | None:
    """USD gateway tự báo (combo free = 0); None khi không có."""
    if not usage:
        return None
    c = usage.get("cost")
    return float(c) if isinstance(c, (int, float)) else None


def pricing() -> dict:
    p = _data_file("pricing.json")
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("models", {})
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def markup(model_id: str, default: float) -> float:
    """Hệ số bán riêng của model (pricing.json "markup"), không có → mặc định toàn cục."""
    t = pricing().get(model_id) or pricing().get(model_id.rsplit("/", 1)[-1]) or {}
    m = t.get("markup")
    return float(m) if isinstance(m, (int, float)) else default


RETRY_STATUS = {401, 402, 403, 404, 408, 429, 500, 502, 503, 504}  # hết token / quá tải / sai model → thử nguồn kế


def routes() -> dict[str, list[str]]:
    """id công khai → chuỗi nguồn dự phòng (pricing.json "routes"). File không có = không fallback."""
    p = _data_file("pricing.json")
    try:
        raw = json.loads(p.read_text(encoding="utf-8")).get("routes") or {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return {k: [str(x) for x in v] if isinstance(v, list) else [str(v)] for k, v in raw.items()}


def targets(model_id: str) -> list[str]:
    """Nguồn thực sự gọi cho 1 id user thấy: chuỗi fallback, hoặc chính nó nếu không khai."""
    return routes().get(model_id) or [model_id]


def public_models() -> list[str]:
    """Id công khai duy nhất user thấy (một id/hạng model, không lộ 86 id nội bộ)."""
    return list(routes())


def cost(model_id: str, prompt: int, completion: int, cached: int = 0) -> float | None:
    """USD gốc của lượt này theo pricing.json; None = chưa khai giá cho model đó."""
    t = pricing().get(model_id) or pricing().get(model_id.rsplit("/", 1)[-1])
    if not t:
        return None
    hit = min(max(cached, 0), max(prompt, 0))
    miss = max(prompt - hit, 0)
    cache_in = t.get("cache_in", t["in"] * 0.1)  # cache hit thường rẻ ~1/10
    return (miss * t["in"] + hit * cache_in + max(completion, 0) * t["out"]) / 1e6
