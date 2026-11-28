import numpy as np
import pytest

from omni import rag


def test_chunk_overlap_and_page(monkeypatch):
    monkeypatch.setattr(rag, "CHUNK_CHARS", 300)
    monkeypatch.setattr(rag, "CHUNK_OVERLAP", 50)
    pages = [{"text": "\n\n".join(f"para{i:02d} " + "x" * 80 for i in range(10)), "source": "a.md", "page": 3}]
    chunks = rag.chunk(pages)
    assert len(chunks) >= 2
    assert all(c["source"] == "a.md" and c["page"] == 3 for c in chunks)
    assert chunks[0]["text"].split("\n\n")[-1] in chunks[1]["text"]  # overlap giữ đuôi chunk trước


def test_index_dir_blocks_traversal(tmp_path):
    assert rag.index_dir(tmp_path, "docs").name == "docs"
    for bad in ["../evil", "..", "a/b", "a\\b", "x/../../y", ""]:
        with pytest.raises(ValueError):
            rag.index_dir(tmp_path, bad)


def test_blocks_cuts_long_paragraph(monkeypatch):
    monkeypatch.setattr(rag, "CHUNK_CHARS", 100)
    blocks = rag._blocks("câu một. " * 40)  # 1 đoạn dài 360 ký tự
    assert len(blocks) >= 3
    assert all(len(b) <= 110 for b in blocks)


def test_bm25_ranks():
    bm = rag.BM25(["con mèo đen", "con chó trắng", "mèo mèo mèo"])
    s = bm.scores("mèo")
    assert s[2] > s[0] > s[1]


def test_search_hybrid_rrf():
    chunks = [{"text": "alpha beta"}, {"text": "gamma delta"}, {"text": "keyword here"}]
    vecs = np.eye(3, dtype=np.float32)
    q_vec = np.array([1, 0, 0], dtype=np.float32)
    idxs = {i for i, _ in rag.search("keyword", chunks, vecs, q_vec, top_k=2)}
    assert 0 in idxs  # dense thắng
    assert 2 in idxs  # bm25 thắng


class FakeEmbedder:
    model_id = "fake"

    def embed(self, texts, batch=16):
        out = []
        for t in texts:
            v = np.zeros(4, dtype=np.float32)
            v[0 if "thuế" in t.lower() else 1] = 1.0
            out.append(v)
        return np.stack(out)


def test_embedder_normalizes(monkeypatch):
    """Embedder.embed trả vector đơn vị — bug numpy 'or' trên array phải bị chặn."""
    import httpx

    class FakeRuntime:
        def ensure(self, model_id, extra_args=()):
            return "http://fake"

    real_client = httpx.Client
    monkeypatch.setattr(rag.httpx, "Client", lambda **kw: real_client(
        transport=httpx.MockTransport(lambda req: httpx.Response(
            200, json={"data": [{"embedding": [3.0, 4.0]}, {"embedding": [0.0, 2.0]}]}))))
    emb = rag.Embedder(FakeRuntime(), __import__("pathlib").Path("."))
    v = emb.embed(["a", "b"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_index_roundtrip_and_query(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "CHUNK_CHARS", 300)
    doc = tmp_path / "luat.md"
    doc.write_text("Quy định về thuế GTGT.\n\n" + "y" * 500 + "\n\nBảo hiểm y tế.", encoding="utf-8")
    models_dir = tmp_path / "models"
    meta = rag.build_index("t", [doc], models_dir, runtime=None, embedder=FakeEmbedder())
    assert meta["chunks"] >= 2 and meta["model"] == "fake"

    res = rag.query("quy định về thuế?", "t", models_dir, runtime=None,
                    chat_fn=lambda msgs: "Thuế GTGT [1]", embedder=FakeEmbedder(), top_k=2)
    assert res["answer"] == "Thuế GTGT [1]"
    assert res["sources"][0]["source"] == "luat.md"


def test_query_missing_index_hints_pull(tmp_path):
    with pytest.raises(RuntimeError, match="mn index"):
        rag.query("q", "chua-co", tmp_path / "models", runtime=None, chat_fn=lambda m: "")


def test_summarize_map_reduce(monkeypatch):
    monkeypatch.setattr(rag, "CHUNK_CHARS", 100)  # ngưỡng one-shot = 300 < 1000 ký tự
    calls = []

    def chat_fn(msgs):
        calls.append(msgs[0]["content"])
        return "tóm tắt"

    chunks = [{"text": "x" * 200} for _ in range(5)]
    out = rag.summarize(chunks, chat_fn)
    assert out == "tóm tắt"
    assert len(calls) == len(chunks) + 1  # map 5 + reduce 1
    assert "mạch lạc" in calls[-1]


def test_summarize_short_doc_one_call():
    calls = []
    out = rag.summarize([{"text": "ngắn"}], lambda m: calls.append(m) or "ok")
    assert out == "ok" and len(calls) == 1
