"""Token usage log — nền tảng tính giá bán lại (cloud model pay-as-you-go).

Mỗi request ghi 1 dòng JSONL: {ts, user, model, kind, prompt, completion}.
Không có giá ở đây: giá/markup là việc của bảng giá từng provider (deepseek, mimo, ...).
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def cached(usage: dict | None) -> int:
    """Token input đã trúng cache: DeepSeek dùng prompt_cache_hit_tokens, llama/MiMo dùng prompt_tokens_details.cached_tokens."""
    if not usage:
        return 0
    return int(usage.get("prompt_cache_hit_tokens")
               or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def record(path: Path, user: str, model: str, usage: dict | None, kind: str = "chat") -> None:
    if not usage or not (usage.get("prompt_tokens") or usage.get("completion_tokens")):
        return
    row = {"ts": int(time.time()), "user": user, "model": model, "kind": kind,
           "prompt": int(usage.get("prompt_tokens") or 0),
           "completion": int(usage.get("completion_tokens") or 0),
           "cached": cached(usage)}
    price = usage.get("cost")  # 9router tự báo cho combo free (0); model trả tiền không kèm
    if isinstance(price, (int, float)):
        row["cost"] = round(float(price), 8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:  # append 1 dòng/lần, an toàn nhiều thread
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # dòng hỏng (ghi dở) bỏ qua, không chết báo cáo
    return rows


def report(path: Path, days: int | None = None, user: str | None = None) -> list[dict]:
    """Tổng theo (ngày, user, model), mới nhất trước."""
    cutoff = time.time() - days * 86400 if days else 0
    agg: dict[tuple, dict] = {}
    for r in load(path):
        if r.get("ts", 0) < cutoff or (user and r.get("user") != user):
            continue
        day = time.strftime("%Y-%m-%d", time.localtime(r.get("ts", 0)))
        key = (day, r.get("user"), r.get("model"), r.get("kind", "chat"))
        e = agg.setdefault(key, {"day": day, "user": r.get("user"), "model": r.get("model"),
                                 "kind": r.get("kind", "chat"), "requests": 0,
                                 "prompt": 0, "completion": 0, "cached": 0, "cost": 0.0})
        e["requests"] += 1
        e["prompt"] += int(r.get("prompt") or 0)
        e["completion"] += int(r.get("completion") or 0)
        e["cached"] += int(r.get("cached") or 0)
        e["cost"] += float(r.get("cost") or 0)
    return sorted(agg.values(), key=lambda e: (e["day"], e["user"], e["model"]), reverse=True)
