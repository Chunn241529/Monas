"""Tray icon cho server monas: tắt hoàn toàn + cập nhật từ GitHub release.

Menu: 'Cập nhật' (check + tải + cài), 'Tắt hoàn toàn' (dọn server + model + thoát).
"""
from __future__ import annotations

import threading


def _load_image():
    try:
        from PIL import Image
        from omni.config import tray_icon_path
        p = tray_icon_path()
        return Image.open(p) if p and p.exists() else None
    except Exception:
        return None


def run(version: str, on_exit, on_update) -> None:
    """Chạy tray trong main thread (block tới khi icon.stop()).

    on_exit(icon) / on_update(icon) chạy ở thread riêng để không chặn menu.
    """
    import pystray

    img = _load_image()

    def _wrap(fn):
        def handler(icon, item):
            threading.Thread(target=fn, args=(icon,), daemon=True).start()
        return handler

    menu = pystray.Menu(
        pystray.MenuItem(f"monas {version}", None, enabled=False),
        pystray.MenuItem("Cập nhật", _wrap(on_update)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Tắt hoàn toàn", _wrap(on_exit)),
    )
    icon = pystray.Icon("monas", img, f"monas {version}", menu)
    icon.run()  # trả về khi on_exit gọi icon.stop()
