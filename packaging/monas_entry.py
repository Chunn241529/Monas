"""Entry PyInstaller cho monas — ép UTF-8 cho stdio (Windows pipe mặc định cp125x sẽ crash khi in tiếng Việt)."""
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from omni.cli import main

raise SystemExit(main())
