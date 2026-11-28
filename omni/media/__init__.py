"""Media helpers."""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path


def to_data_uri(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
