"""Tự cập nhật: kiểm tra/tải bản mới chạy nền, áp dụng ở lần khởi động kế tiếp.

Chỉ áp dụng cho bản cài (frozen) — bản chạy source chỉ kiểm tra. Không kill app giữa chừng:
helper PowerShell chờ process thoát rồi mới cài (xem updater.apply_update).
"""
from __future__ import annotations

import logging
import sys
import threading

from omni import updater

log = logging.getLogger("omni.update")


def apply_pending() -> bool:
    """Có bản mới đã tải sẵn → giao helper cài rồi thoát; helper tự chạy lại bản mới."""
    if not getattr(sys, "frozen", False):
        return False
    p = updater.pending()
    if not p:
        return False
    if updater.apply_update(p["path"]):
        log.info("đang cập nhật lên %s — process sẽ thoát để helper cài", p.get("latest"))
        return True
    return False


def start(cfg) -> threading.Thread | None:
    """Thread nền: refresh ngay sau 20s rồi mỗi cfg.update_hours giờ."""
    if not cfg.update_auto:
        return None

    def loop() -> None:
        threading.Event().wait(20)  # nhường startup (model load, webd) xong trước
        while True:
            try:
                st = updater.refresh()
                if st.get("ready"):
                    log.info("có bản %s, sẽ áp dụng ở lần khởi động sau", st.get("latest"))
                elif st.get("available"):
                    log.info("có bản %s (chưa tải được: %s)", st.get("latest"), st.get("error") or "đang chờ")
                elif st.get("error"):
                    log.debug("kiểm tra cập nhật lỗi: %s", st["error"])
            except Exception as e:  # noqa: BLE001 — không làm chết server vì update
                log.debug("vòng cập nhật lỗi: %s", e)
            threading.Event().wait(max(1.0, float(cfg.update_hours)) * 3600)

    t = threading.Thread(target=loop, name="autoupdate", daemon=True)
    t.start()
    return t
