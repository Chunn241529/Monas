import json

import httpx
import pytest

from omni import registry


def test_resolve_alias():
    m = registry.resolve("gemma-3-4b")
    assert m.kind == "llm"
    assert m.files == ["gemma-3-4b-it-Q4_K_M.gguf", "mmproj-model-f16.gguf"]
    assert m.dest == "gemma-3-4b"
    o = registry.resolve("lfm3-omni")
    assert o.files == ["LFM3-Omni-2B-F16.gguf", "mmproj-LFM3-Omni-2B-F16.gguf"]


def test_resolve_unknown_spec():
    with pytest.raises(ValueError, match="spec không rõ"):
        registry.resolve("nope")


def test_resolve_hf_quant(monkeypatch):
    monkeypatch.setattr(registry, "_tree", lambda repo: [
        "model-Q4_K_M.gguf", "model-Q8_0.gguf", "mmproj-x.gguf", "BF16/model.gguf",
    ])
    m = registry.resolve("org/repo:Q4_K_M")
    assert m.files == ["model-Q4_K_M.gguf", "mmproj-x.gguf"]  # mmproj auto-đính kèm
    assert m.kind == "llm"


def test_resolve_hf_quant_multi_match(monkeypatch):
    monkeypatch.setattr(registry, "_tree", lambda repo: ["model-Q4_K_M.gguf", "model-Q4_K_S.gguf"])
    with pytest.raises(ValueError, match="--file"):
        registry.resolve("org/repo:Q4_K")


def test_resolve_mmproj_matches_quant(monkeypatch):
    """Repo có nhiều mmproj theo quant → phải chọn mmproj cùng quant, không lấy đại cái đầu."""
    monkeypatch.setattr(registry, "_tree", lambda repo: [
        "model-Q4_K_M.gguf", "mmproj-model-BF16.gguf", "mmproj-model-Q4_K_M.gguf",
    ])
    m = registry.resolve("org/repo:Q4_K_M")
    assert m.files == ["model-Q4_K_M.gguf", "mmproj-model-Q4_K_M.gguf"]


def test_resolve_hf_explicit_file(monkeypatch):
    monkeypatch.setattr(registry, "_tree", lambda repo: ["model-Q4_K_M.gguf", "model-Q8_0.gguf"])
    m = registry.resolve("org/repo", file="model-Q8_0.gguf")
    assert m.files == ["model-Q8_0.gguf"]


def test_pull_resume_sends_range(cfg):
    seen = []

    def handler(request):
        seen.append(request.headers.get("range"))
        if request.headers.get("range") == "bytes=2-":
            return httpx.Response(206, content=b"CD")
        return httpx.Response(200, content=b"ABCD")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest_dir = cfg.models_dir / "voice-vi"
    dest_dir.mkdir(parents=True)
    (dest_dir / "vi_VN-vais1000-medium.onnx.part").write_bytes(b"AB")  # tải dở
    (dest_dir / "vi_VN-vais1000-medium.onnx.json").write_bytes(b"done")  # đã đủ

    entry = registry.pull("voice-vi", cfg.models_dir, client=client)

    assert (dest_dir / "vi_VN-vais1000-medium.onnx").read_bytes() == b"ABCD"  # resume đúng offset
    assert (dest_dir / "vi_VN-vais1000-medium.onnx.json").read_bytes() == b"done"  # không tải lại
    assert seen == ["bytes=2-"]  # file đã đủ bị bỏ qua, không request
    assert entry["kind"] == "tts"


def test_pull_restarts_when_server_ignores_range(cfg):
    """Server trả 200 cho Range request (bỏ Range) → phải ghi lại từ đầu, không append lệch."""
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"ABCD")))
    dest_dir = cfg.models_dir / "voice-vi"
    dest_dir.mkdir(parents=True)
    (dest_dir / "vi_VN-vais1000-medium.onnx.part").write_bytes(b"XY")
    (dest_dir / "vi_VN-vais1000-medium.onnx.json").write_bytes(b"done")

    registry.pull("voice-vi", cfg.models_dir, client=client)

    assert (dest_dir / "vi_VN-vais1000-medium.onnx").read_bytes() == b"ABCD"


def test_pull_reports_progress(cfg):
    calls = []
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"ABCD")))
    dest_dir = cfg.models_dir / "voice-vi"
    dest_dir.mkdir(parents=True)
    (dest_dir / "vi_VN-vais1000-medium.onnx.json").write_bytes(b"done")  # file thứ 2 bỏ qua

    registry.pull("voice-vi", cfg.models_dir, client=client,
                  progress=lambda name, done, total: calls.append((name, done, total)))
    assert calls[-1] == ("vi_VN-vais1000-medium.onnx", 4, 4)


def test_download_parallel_chunks_and_resume(cfg, monkeypatch):
    """File lớn → nhiều request Range song song, ghép đúng byte; resume bỏ dải đã xong."""
    monkeypatch.setattr(registry, "_PARALLEL_MIN", 8)
    monkeypatch.setattr(registry, "_CHUNK", 4)
    monkeypatch.setattr(registry, "WORKERS", 4)
    data = bytes(range(40))  # 10 dải x 4 bytes
    seen = []

    def handler(req):
        rng = req.headers.get("range")
        seen.append(rng)
        if rng is None:  # request đầu (dò size) → 200 full
            return httpx.Response(200, content=data)
        a, b = (int(x) for x in rng.split("=")[1].split("-"))
        return httpx.Response(206, content=data[a:b + 1],
                              headers={"content-range": f"bytes {a}-{b}/{len(data)}"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg.models_dir.mkdir(parents=True)
    dest = cfg.models_dir / "big.gguf"
    calls = []
    registry._download(client, "http://hf/x", dest, progress=lambda n, d, t: calls.append((n, d, t)))
    assert dest.read_bytes() == data
    assert calls[-1] == ("big.gguf", 40, 40)
    chunk_reqs = [s for s in seen if s and s != "bytes=0-0"]
    assert len(chunk_reqs) == 10  # đủ 10 dải, mỗi dải đúng 1 request
    assert not (cfg.models_dir / "big.gguf.part.done").exists()

    # resume: 3 dải đầu đã xong (sidecar) → chỉ tải 7 dải còn lại
    dest.unlink()
    seen.clear()
    part = cfg.models_dir / "big.gguf.part"
    part.write_bytes(data[:12] + bytes(28))  # preallocate đủ total, 3 dải đầu đúng dữ liệu
    (cfg.models_dir / "big.gguf.part.done").write_text("0\n1\n2\n")
    registry._download(client, "http://hf/x", dest)
    assert dest.read_bytes() == data
    assert len([s for s in seen if s and s != "bytes=0-0"]) == 7


def test_pull_stt_uses_snapshot(cfg, monkeypatch):
    calls = {}

    def fake_snapshot(repo, local_dir=None):
        calls["repo"] = repo
        calls["local_dir"] = local_dir

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    entry = registry.pull("whisper-small", cfg.models_dir)
    assert calls["repo"] == "Systran/faster-whisper-small"
    assert entry["kind"] == "stt"
    assert registry.manifest(cfg.models_dir)["whisper-small"]["repo"] == "Systran/faster-whisper-small"


def test_manifest_roundtrip_and_list(cfg):
    (cfg.models_dir / "m").mkdir(parents=True)
    (cfg.models_dir / "m" / "a.gguf").write_bytes(b"12345")
    (cfg.models_dir / "manifest.json").write_text(json.dumps(
        {"x": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "m", "pulled_at": "t"}}))
    rows = registry.list_models(cfg.models_dir)
    assert rows == [{"spec": "x", "repo": "o/r", "kind": "llm", "size": 5, "base": ""}]


def test_require_missing_names_pull_command(cfg):
    with pytest.raises(RuntimeError, match="mn pull whisper-small"):
        registry.require("stt", cfg.models_dir)
    with pytest.raises(RuntimeError, match="mn pull voice-vi"):
        registry.require("tts", cfg.models_dir)


def test_gguf_paths(cfg):
    (cfg.models_dir / "m").mkdir(parents=True)
    (cfg.models_dir / "manifest.json").write_text(json.dumps(
        {"x": {"repo": "o/r", "kind": "llm", "files": ["a.gguf", "mmproj-x.gguf"], "dest": "m", "pulled_at": "t"}}))
    gguf, mmproj = registry.gguf_paths(cfg.models_dir, "x")
    assert gguf.name == "a.gguf"
    assert mmproj.name == "mmproj-x.gguf"
    with pytest.raises(RuntimeError, match="mn pull"):
        registry.gguf_paths(cfg.models_dir, "missing")


def test_rm_base_keeps_derived_models_and_files(tmp_path, monkeypatch):
    """Xóa model gốc không được xóa lây entry create/cp — file giữ tới khi entry cuối bị xóa."""
    import json

    from omni import modelfile, registry

    monkeypatch.setenv("MONAS_PRICING", str(tmp_path / "none.json"))
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "b.gguf").write_bytes(b"x")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"base": {"repo": "r", "kind": "llm", "files": ["b.gguf"], "dest": "base"}}), encoding="utf-8")
    modelfile.create("c1", tmp_path, "FROM base\nSYSTEM hi")
    modelfile.copy("base", "c2", tmp_path)

    e = registry.remove("base", tmp_path)
    assert e["kept"] is True
    mf = registry.manifest(tmp_path)
    assert set(mf) == {"c1", "c2"}  # không xóa lây
    assert (tmp_path / "base" / "b.gguf").exists()

    registry.remove("c1", tmp_path)
    registry.remove("c2", tmp_path)
    assert registry.manifest(tmp_path) == {}
    assert not (tmp_path / "base").exists()  # entry cuối → xóa file
