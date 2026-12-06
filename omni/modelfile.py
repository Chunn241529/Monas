"""Modelfile kiểu ollama — `FROM` model đã pull + `PARAMETER`/`SYSTEM` → model dẫn xuất.

Không copy gguf: entry mới trong manifest.json trỏ chung `dest` của base (tạo tức thì, 0 byte thêm).
Param/system áp ở chat.complete nên CLI, server, voice, RAG đều ăn.
"""
from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path

from omni import cloud, registry

# PARAMETER hợp lệ = đúng những field chat.complete chuyển tiếp được cho llama-server
from omni.chat import FORWARD

_ALLOWED = FORWARD - {"tools", "tool_choice"}
_ALIAS = {"num_predict": "n_predict"}  # tên ollama → tên llama-server

_SYS_BLOCK = re.compile(r'^SYSTEM\s+"""\n?(.*?)\n?"""', re.S | re.M)
_INT = re.compile(r"-?\d+")
_FLOAT = re.compile(r"-?\d*\.\d+")


def _value(k: str, v: str, where: str):
    if _INT.fullmatch(v):
        return int(v)
    if _FLOAT.fullmatch(v):
        return float(v)
    if v[:1] in "\"'":
        try:
            parts = shlex.split(v)
        except ValueError as e:
            raise ValueError(f"{where}: chuỗi hỏng — {e}") from e
        return " ".join(parts)
    return v


def parse(text: str) -> dict:
    """Modelfile → {from, system, params}. Chỉ FROM/SYSTEM/PARAMETER (+ # comment)."""
    out: dict = {"from": "", "system": "", "params": {}}
    m = _SYS_BLOCK.search(text)
    if m:
        out["system"] = m.group(1).strip("\n")
        text = text[: m.start()] + text[m.end():]
    for lineno, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        instr, _, rest = s.partition(" ")
        instr, rest = instr.upper(), rest.strip()
        if instr == "FROM":
            out["from"] = rest
        elif instr == "SYSTEM":
            out["system"] = str(_value("SYSTEM", rest, f"dòng {lineno}"))
        elif instr == "PARAMETER":
            k, _, v = rest.partition(" ")
            k = _ALIAS.get(k.strip().lower(), k.strip().lower())
            if not k or not v.strip():
                raise ValueError(f"dòng {lineno}: PARAMETER cần tên và giá trị")
            if k not in _ALLOWED:
                raise ValueError(f"dòng {lineno}: PARAMETER {k!r} không hỗ trợ — dùng: {', '.join(sorted(_ALLOWED))}")
            val = _value(k, v.strip(), f"dòng {lineno}")
            if k == "stop":
                out["params"]["stop"] = [*out["params"].get("stop", []), val]
            else:
                out["params"][k] = val
        else:
            raise ValueError(f"dòng {lineno}: chỉ hỗ trợ FROM / SYSTEM / PARAMETER — gặp {instr!r}")
    if not out["from"]:
        raise ValueError("Modelfile thiếu FROM <model đã pull>")
    return out


def _valid_name(name: str) -> None:
    if not name or any(c.isspace() for c in name):
        raise ValueError(f"tên model không hợp lệ: {name!r}")
    if name in cloud.public_models():  # không cho model local chiếm id cloud công khai
        raise ValueError(f"tên {name!r} trùng id model cloud — chọn tên khác")


def _check_new(name: str, mf: dict) -> None:
    _valid_name(name)
    if name in mf and not mf[name].get("base"):
        raise RuntimeError(f"{name!r} là model đã pull — không đè, chọn tên khác")


def create(name: str, models_dir: Path, text: str) -> dict:
    """`mn create NAME -f Modelfile` — model dẫn xuất từ model đã pull (hoặc từ model dẫn xuất khác)."""
    spec = parse(text)
    models_dir = Path(models_dir)
    mf = registry.manifest(models_dir)
    _check_new(name, mf)
    base = mf.get(spec["from"])
    if not base:
        raise RuntimeError(f"FROM {spec['from']!r} chưa pull — `mn pull {spec['from']}` trước")
    if base["kind"] not in ("llm", "embed"):
        raise RuntimeError(f"FROM {spec['from']!r} là {base['kind']} — chỉ tạo từ llm/embed")
    entry = {
        "repo": base["repo"],
        "kind": base["kind"],
        "files": list(base["files"]),
        "dest": base["dest"],  # zero-copy: chung thư mục gguf, xóa base thì rm có guard
        "pulled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base": spec["from"],
        "modelfile": text,
        "params": spec["params"],
        "system": spec["system"],
    }
    mf[name] = entry
    (models_dir / "manifest.json").write_text(
        json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def copy(src: str, dst: str, models_dir: Path) -> dict:
    """`mn cp SRC DST` — nhân bản entry (không tải lại, không copy file)."""
    models_dir = Path(models_dir)
    mf = registry.manifest(models_dir)
    if src not in mf:
        raise RuntimeError(f"model {src!r} chưa pull — `mn pull {src}` trước")
    _valid_name(dst)
    if dst in mf:
        raise RuntimeError(f"{dst!r} đã tồn tại — `mn rm {dst}` trước")
    entry = {**mf[src], "base": mf[src].get("base") or src, "copied_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    mf[dst] = entry
    (models_dir / "manifest.json").write_text(
        json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry
