"""Model registry — `mn pull` kiểu ollama: alias | org/repo | org/repo:QUANT từ HuggingFace."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx

HF = "https://huggingface.co"

ALIASES: dict[str, dict] = {
    "gemma-3-4b": {
        "kind": "llm",
        "repo": "ggml-org/gemma-3-4b-it-GGUF",
        "files": ["gemma-3-4b-it-Q4_K_M.gguf", "mmproj-model-f16.gguf"],
    },
    "lfm3-omni": {
        "kind": "llm",
        "repo": "LiquidAI/LFM3-Omni-2B-GGUF",
        "files": ["LFM3-Omni-2B-F16.gguf", "mmproj-LFM3-Omni-2B-F16.gguf"],
    },
    "qwen3-embed": {
        "kind": "embed",
        "repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "files": ["Qwen3-Embedding-0.6B-Q8_0.gguf"],
    },
    "whisper-small": {"kind": "stt", "repo": "Systran/faster-whisper-small"},
    "whisper-base": {"kind": "stt", "repo": "Systran/faster-whisper-base"},
    "voice-vi": {
        "kind": "tts",
        "repo": "rhasspy/piper-voices",
        "files": [
            "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx",
            "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json",
        ],
    },
    "voice-en": {
        "kind": "tts",
        "repo": "rhasspy/piper-voices",
        "files": [
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
        ],
    },
}

PULL_HINT = {
    "stt": "mn pull whisper-small",
    "tts": "mn pull voice-vi",
    "vision": "mn pull gemma-3-4b",
    "embed": "mn pull qwen3-embed",
}


@dataclass
class ModelSpec:
    spec: str
    repo: str
    kind: str  # llm | stt | tts
    files: list[str] = field(default_factory=list)  # repo-relative paths
    dest: str = ""  # subdir under models_dir


def _slug(spec: str) -> str:
    return spec.replace("/", "--").replace(":", "--")


def _tree(repo: str, client: httpx.Client | None = None) -> list[str]:
    c = client or httpx.Client(timeout=30)
    r = c.get(f"{HF}/api/models/{repo}/tree/main", params={"recursive": "true"})
    r.raise_for_status()
    return [e["path"] for e in r.json() if e.get("type") == "file"]


def resolve(spec: str, file: str | None = None) -> ModelSpec:
    if spec in ALIASES and not file:
        a = ALIASES[spec]
        return ModelSpec(spec, a["repo"], a["kind"], list(a.get("files", [])), _slug(spec))
    if "/" not in spec:
        raise ValueError(f"spec không rõ: {spec!r} — alias {sorted(ALIASES)} hoặc `mn pull org/repo[:QUANT]`")
    repo, _, quant = spec.partition(":")
    paths = _tree(repo)
    ggufs = [p for p in paths if p.endswith(".gguf") and "mmproj" not in p.lower() and not p.startswith("BF16/")]
    if file:
        matches = [p for p in paths if p == file or Path(p).name == file]
    elif quant:
        matches = [p for p in ggufs if quant.lower() in Path(p).name.lower()]
    else:
        matches = ggufs
    if not matches:
        raise ValueError(f"{repo}: không có file khớp {file or quant or '(1 gguf)'}. gguf: {ggufs}")
    if len(matches) > 1:
        raise ValueError(f"{spec}: khớp {len(matches)} file — chọn lại bằng --file:\n  " + "\n  ".join(matches))
    chosen = matches[0]
    files = [chosen]
    kind = "tts" if chosen.endswith(".onnx") else "llm"
    if kind == "llm":
        mmproj = [p for p in paths if "mmproj" in p.lower() and p.endswith(".gguf")]
        if mmproj:
            tag = Path(chosen).stem.split("-")[-1]  # quant tag, vd Q4_K_M
            files.append(next((p for p in mmproj if tag.lower() in Path(p).name.lower()), mmproj[0]))
    return ModelSpec(spec, repo, kind, files, _slug(spec))


# Tải song song: file >= _PARALLEL_MIN chia dải _CHUNK, WORKERS request Range cùng lúc
# (1 connection bị CDN throttle — nhiều connection = hết băng thông). Đổi qua env nếu cần:
#   MONAS_PULL_WORKERS=16 mn pull ...
_PARALLEL_MIN = 32 << 20
_CHUNK = 32 << 20
WORKERS = max(1, min(32, int(os.environ.get("MONAS_PULL_WORKERS") or 8)))


def _donefile(part: Path) -> Path:
    """Sidecar ghi chỉ số dải đã tải xong — để resume mà không phải tải lại dải đủ."""
    return part.with_name(part.name + ".done")


def _range_capable(client: httpx.Client, url: str) -> bool:
    try:
        with client.stream("GET", url, headers={"Range": "bytes=0-0"}, follow_redirects=True) as r:
            return r.status_code == 206
    except httpx.HTTPError:
        return False


def _download(client: httpx.Client, url: str, dest: Path, progress=None) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return  # đã tải rồi — pull lại chỉ tải file thiếu
    part = dest.with_suffix(dest.suffix + ".part")
    df = _donefile(part)
    if df.exists() and not part.exists():
        df.unlink()  # sidecar mồ côi
    # có sidecar = part đang ở chế độ song song (đã preallocate đủ total) → done tính theo sidecar,
    # không theo size file (size = total ≠ đã tải xong!)
    done = 0 if df.exists() else (part.stat().st_size if part.exists() else 0)
    headers = {"Range": f"bytes={done}-"} if done else {}
    with client.stream("GET", url, headers=headers, follow_redirects=True) as r:
        if r.status_code not in (200, 206):
            r.raise_for_status()
        ranges_ok = r.status_code == 206
        cr = r.headers.get("content-range") or ""
        if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
            total = int(cr.rsplit("/", 1)[1])
        else:
            total = (done if ranges_ok else 0) + int(r.headers.get("content-length") or 0)
        if not ranges_ok and done:
            done = 0  # server bỏ qua Range → file .part vô dụng, tải lại từ đầu
        if (ranges_ok or _range_capable(client, url)) and (df.exists() or total - done >= _PARALLEL_MIN):
            r.close()
            _download_parallel(client, url, part, dest.name, total, progress)
            part.replace(dest)
            return
        df.unlink(missing_ok=True)  # tải 1 luồng từ đầu — bỏ lưới dải cũ
        with open(part, "ab" if done else "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(dest.name, done, total)
    part.replace(dest)


def _download_parallel(client: httpx.Client, url: str, part: Path, name: str, total: int,
                       progress=None) -> None:
    """Tải dải song song, ghi thẳng vào offset trong .part (không ghép/ghép file)."""
    df = _donefile(part)
    n = (total + _CHUNK - 1) // _CHUNK
    complete: set[int] = set()
    if df.exists():
        complete = {int(x) for x in df.read_text().split() if x.isdigit()}
    elif part.exists():  # resume từ đường 1 luồng cũ: prefix liên tục, dải dở thì tải lại
        prefix = part.stat().st_size
        complete = {i for i in range(n) if (i + 1) * _CHUNK <= prefix}
    df.write_text("".join(f"{i}\n" for i in sorted(complete)))  # kiêm marker "part preallocate đủ"
    if not part.exists() or part.stat().st_size < total:
        with open(part, "r+b" if part.exists() else "wb") as f:
            f.seek(total - 1)
            f.write(b"\0")  # cấp phát sẵn dung lượng — worker ghi đè vào chỗ trống
    state = {"done": sum(min(_CHUNK, total - i * _CHUNK) for i in complete)}
    lock = threading.Lock()

    def fetch(i: int) -> None:
        a, b = i * _CHUNK, min((i + 1) * _CHUNK, total) - 1
        last: Exception | None = None
        for attempt in range(3):
            try:
                with client.stream("GET", url, headers={"Range": f"bytes={a}-{b}"},
                                   follow_redirects=True) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"{name}: server trả {r.status_code} thay vì 206 cho Range {a}-{b}")
                    got = 0
                    with open(part, "r+b") as f:
                        f.seek(a)
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
                            got += len(chunk)
                if got != b - a + 1:  # thiếu bytes = file hỏng âm thầm — thử lại dải này
                    raise OSError(f"dải {a}-{b}: nhận {got}/{b - a + 1} bytes")
                with lock:
                    state["done"] += b - a + 1
                    with open(df, "a", encoding="utf-8") as fh:
                        fh.write(f"{i}\n")
                    if progress:
                        progress(name, state["done"], total)
                return
            except (httpx.HTTPError, OSError) as e:
                last = e
                time.sleep(1 + attempt)
        raise RuntimeError(f"{name}: tải dải {a}-{b} thất bại sau 3 lần — {last}")

    with ThreadPoolExecutor(max_workers=min(WORKERS, n)) as ex:
        for fu in [ex.submit(fetch, i) for i in range(n) if i not in complete]:
            fu.result()
    df.unlink(missing_ok=True)


def pull(spec: str, models_dir: Path, file: str | None = None, client: httpx.Client | None = None,
         progress=None) -> dict:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    m = resolve(spec, file)
    dest = models_dir / m.dest
    if m.kind == "stt":
        from huggingface_hub import snapshot_download

        snapshot_download(m.repo, local_dir=str(dest))
    else:
        dest.mkdir(parents=True, exist_ok=True)
        c = client or httpx.Client(timeout=60)
        for rel in m.files:
            _download(c, f"{HF}/{m.repo}/resolve/main/{rel}", dest / Path(rel).name, progress=progress)
    entry = {
        "repo": m.repo,
        "kind": m.kind,
        "files": [Path(f).name for f in m.files],
        "dest": m.dest,
        "pulled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    mf = manifest(models_dir)
    mf[spec] = entry
    (models_dir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def remove(spec: str, models_dir: Path) -> dict:
    """Xóa entry; file gguf chỉ xóa khi KHÔNG còn entry nào (model create/cp) trỏ cùng thư mục.

    Model dẫn xuất sống độc lập: xóa base không làm mất entry con, và ngược lại.
    """
    models_dir = Path(models_dir)
    mf = manifest(models_dir)
    e = mf.pop(spec, None)
    if not e:
        raise RuntimeError(f"model {spec!r} chưa pull — không có gì để xóa")
    dest = str(e.get("dest") or "")
    shared = [s for s, o in mf.items() if dest and o.get("dest") == dest]
    e["kept"] = bool(shared and (models_dir / dest).exists())
    if dest and not shared:
        shutil.rmtree(models_dir / dest, ignore_errors=True)
    (models_dir / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    return e

def manifest(models_dir: Path) -> dict:
    p = Path(models_dir) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def list_models(models_dir: Path) -> list[dict]:
    rows = []
    for spec, e in sorted(manifest(models_dir).items()):
        dest = Path(models_dir) / e["dest"]
        size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) if dest.exists() else 0
        rows.append({"spec": spec, "repo": e["repo"], "kind": e["kind"], "size": size,
                     "base": e.get("base", "")})
    return rows


def require(kind: str, models_dir: Path) -> None:
    entries = manifest(models_dir).values()
    if kind == "vision":
        ok = any(e["kind"] == "llm" and any("mmproj" in f.lower() for f in e["files"]) for e in entries)
    else:
        ok = any(e["kind"] == kind for e in entries)
    if not ok:
        raise RuntimeError(f"thiếu model {kind} — chạy `{PULL_HINT.get(kind, 'mn pull <spec>')}` trước")


def gguf_paths(models_dir: Path, spec: str) -> tuple[Path, Path | None]:
    e = manifest(models_dir).get(spec)
    if not e or e["kind"] not in ("llm", "embed"):
        raise RuntimeError(f"model {spec!r} chưa pull — chạy `mn pull {spec}` trước")
    dest = Path(models_dir) / e["dest"]
    gguf = dest / e["files"][0]
    mmproj = next((dest / f for f in e["files"] if "mmproj" in f.lower()), None)
    return gguf, mmproj


def stt_dir(models_dir: Path, prefer: str | None = None) -> Path:
    entries = [e for e in manifest(models_dir).values() if e["kind"] == "stt"]
    if not entries:
        raise RuntimeError(f"thiếu model stt — chạy `{PULL_HINT['stt']}` trước")
    e = next((e for e in entries if e["dest"] == prefer), entries[0])
    return Path(models_dir) / e["dest"]


def tts_paths(models_dir: Path, name: str) -> tuple[Path, Path] | None:
    for e in manifest(models_dir).values():
        if e["kind"] != "tts":
            continue
        dest = Path(models_dir) / e["dest"]
        for f in e["files"]:
            if f == f"{name}.onnx":
                return dest / f, dest / f"{f}.json"
    return None
