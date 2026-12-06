"""RAG + summary: chunk → embed (Qwen3-Embedding qua llama-server) → hybrid search (BM25+dense, RRF) → trả lời trích dẫn.

Kỹ thuật: structure-aware chunking (đoạn văn + overlap), hybrid retrieval BM25 + cosine,
Reciprocal Rank Fusion, prompt grounded trích dẫn [n]. Nâng cấp sau: rerank (llama-server --rerank).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from omni.runtime import LlamaRuntime

EMBED_MODEL = "qwen3-embed"
CHUNK_CHARS = 1800
CHUNK_OVERLAP = 250
RRF_K = 60
QUERY_INSTRUCT = "Instruct: Given a question, retrieve relevant passages that answer it\nQuery: "
SYSTEM_RAG = ("Bạn là trợ lý trả lời dựa trên tài liệu. Chỉ dùng thông tin trong các đoạn tài liệu "
              "được cung cấp, trích dẫn nguồn dạng [1], [2]. Nếu tài liệu không chứa thông tin, "
              "nói rõ không tìm thấy trong tài liệu.")


# ---------- đọc + chunk ----------

def read_doc(path: Path) -> list[dict]:
    """[{text, source, page}] — pdf giữ số trang, còn lại page=None."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return [{"text": p.extract_text() or "", "source": path.name, "page": i + 1}
                for i, p in enumerate(PdfReader(str(path)).pages)]
    return [{"text": path.read_text(encoding="utf-8", errors="replace"), "source": path.name, "page": None}]


def _blocks(text: str) -> list[str]:
    """Đoạn văn ≤ CHUNK_CHARS (đoạn dài quá thì cắt theo câu)."""
    out = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        while len(para) > CHUNK_CHARS:
            cut = para.rfind(". ", 0, CHUNK_CHARS) + 1 or para.rfind("\n", 0, CHUNK_CHARS) + 1 or CHUNK_CHARS
            out.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            out.append(para)
    return out


def chunk(pages: list[dict]) -> list[dict]:
    """Ghép block thành chunk ~CHUNK_CHARS với overlap CHUNK_OVERLAP, giữ source/page."""
    out: list[dict] = []
    for pg in pages:
        blocks = _blocks(pg["text"])
        buf: list[str] = []
        size = 0
        for b in blocks:
            if size + len(b) > CHUNK_CHARS and buf:
                out.append({"text": "\n\n".join(buf), "source": pg["source"], "page": pg["page"]})
                tail: list[str] = []
                for p2 in reversed(buf):  # giữ đuôi làm overlap
                    tail.insert(0, p2)
                    if sum(len(x) for x in tail) >= CHUNK_OVERLAP:
                        break
                buf, size = tail, sum(len(x) for x in tail)
            buf.append(b)
            size += len(b) + 2
        if buf:
            out.append({"text": "\n\n".join(buf), "source": pg["source"], "page": pg["page"]})
    return out


# ---------- BM25 ----------

def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tok = [_tokens(c) for c in corpus]
        self.n = max(len(self.tok), 1)
        self.dl = [len(t) for t in self.tok]
        self.avgdl = (sum(self.dl) / self.n) or 1.0
        self.tf = [Counter(t) for t in self.tok]
        df: Counter = Counter()
        for t in self.tok:
            df.update(set(t))
        self.idf = {w: float(np.log(1 + (self.n - d + 0.5) / (d + 0.5))) for w, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for w in _tokens(query):
            if w not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


# ---------- embed qua llama-server ----------

class Embedder:
    def __init__(self, runtime: LlamaRuntime, models_dir: Path, model_id: str = EMBED_MODEL):
        self.runtime, self.models_dir, self.model_id = runtime, Path(models_dir), model_id

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        base = self.runtime.ensure(self.model_id, extra_args=("--embeddings", "--pooling", "last"))
        key = getattr(self.runtime, "api_key", lambda m: "")(self.model_id)
        hdr = {"Authorization": f"Bearer {key}"} if key else {}
        vecs: list[list[float]] = []
        with httpx.Client(timeout=300, headers=hdr) as c:
            for i in range(0, len(texts), batch):
                r = c.post(f"{base}/v1/embeddings", json={"input": texts[i:i + batch]}, headers=hdr)
                r.raise_for_status()
                vecs += [d["embedding"] for d in r.json()["data"]]
        arr = np.asarray(vecs, dtype=np.float32)
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)  # cosine sẵn
        return arr


# ---------- index ----------

def _safe_index_name(name: str) -> str:
    """Chặn path traversal: chỉ cho tên đơn giản, không có / \\ .. (tránh ghi file bậy ra ngoài)."""
    if not name or ".." in name or "/" in name or "\\" in name:
        raise ValueError(f"tên index không hợp lệ: {name!r}")
    return name


def index_dir(models_dir: Path, name: str) -> Path:
    return Path(models_dir).parent / "indexes" / _safe_index_name(name)


def build_index(name: str, paths: list[Path], models_dir: Path, runtime: LlamaRuntime,
                embedder: Embedder | None = None) -> dict:
    pages = [pg for p in paths for pg in read_doc(Path(p))]
    chunks = chunk(pages)
    emb = embedder or Embedder(runtime, models_dir)
    vecs = emb.embed([c["text"] for c in chunks])
    d = index_dir(models_dir, name)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(d / "vectors.npy", vecs)
    meta = {"model": emb.model_id, "chunks": len(chunks), "dim": int(vecs.shape[1])}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def load_index(models_dir: Path, name: str) -> tuple[list[dict], np.ndarray]:
    d = index_dir(models_dir, name)
    if not (d / "chunks.jsonl").exists():
        raise RuntimeError(f"index {name!r} chưa có — chạy `mn index <file-or-dir> --name {name}` trước")
    chunks = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return chunks, np.load(d / "vectors.npy")


# ---------- hybrid search + RRF ----------

def search(query: str, chunks: list[dict], vecs: np.ndarray, q_vec: np.ndarray, top_k: int = 6) -> list[tuple[int, float]]:
    dense = vecs @ q_vec
    sparse = BM25([c["text"] for c in chunks]).scores(query)
    n_cand = min(len(chunks), top_k * 4)
    fused: dict[int, float] = {}
    for score in (dense, sparse):
        for rank, idx in enumerate(np.argsort(-score)[:n_cand]):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (RRF_K + rank + 1)
    ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [(i, fused[i]) for i in ranked]


# ---------- answer + summary ----------

def answer(query: str, chunks: list[dict], hits: list[tuple[int, float]], chat_fn) -> dict:
    parts, sources = [], []
    for n, (idx, _score) in enumerate(hits, 1):
        c = chunks[idx]
        loc = c["source"] + (f" tr.{c['page']}" if c.get("page") else "")
        parts.append(f"[{n}] ({loc})\n{c['text']}")
        sources.append({"n": n, "source": c["source"], "page": c.get("page")})
    user = "Đoạn tài liệu:\n\n" + "\n\n".join(parts) + f"\n\nCâu hỏi: {query}"
    msgs = [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": user}]
    return {"answer": chat_fn(msgs), "sources": sources}


def summarize(chunks: list[dict], chat_fn, focus: str | None = None) -> str:
    texts = [c["text"] for c in chunks]
    focus_s = f" Tập trung vào: {focus}." if focus else ""
    if sum(len(t) for t in texts) <= CHUNK_CHARS * 3:
        return chat_fn([{"role": "user", "content": f"Tóm tắt văn bản sau.{focus_s}\n\n" + "\n\n".join(texts)}])
    partials = [chat_fn([{"role": "user", "content": f"Tóm tắt đoạn sau.{focus_s}\n\n{t}"}]) for t in texts]
    joined = "\n\n".join(partials)
    return chat_fn([{"role": "user", "content": f"Tóm tắt các phần sau thành một bản tóm tắt mạch lạc.{focus_s}\n\n{joined}"}])


def query(q: str, name: str, models_dir: Path, runtime: LlamaRuntime, chat_fn,
          top_k: int = 6, embedder: Embedder | None = None) -> dict:
    chunks, vecs = load_index(models_dir, name)
    emb = embedder or Embedder(runtime, models_dir)
    q_vec = emb.embed([QUERY_INSTRUCT + q])[0]
    hits = search(q, chunks, vecs, q_vec, top_k)
    return answer(q, chunks, hits, chat_fn)
