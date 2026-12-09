import json

from fastapi.testclient import TestClient

from omni.server import create_app


def client(cfg, fake_runtime):
    return TestClient(create_app(cfg, fake_runtime))


def test_health(cfg, fake_runtime):
    r = client(cfg, fake_runtime).get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_id"] == "m"


def test_models(cfg, fake_runtime):
    (cfg.models_dir / "m").mkdir(parents=True)
    (cfg.models_dir / "manifest.json").write_text(json.dumps(
        {"x": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "m", "pulled_at": "t"}}))
    r = client(cfg, fake_runtime).get("/v1/models")
    assert r.json() == {"object": "list", "data": [{"id": "x", "object": "model", "owned_by": "o/r"}]}


def test_chat_completions_non_stream(cfg, fake_runtime, fake_llama, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama)
    r = client(cfg, fake_runtime).post("/v1/chat/completions",
                                       json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    assert r.json()["choices"][0]["message"]["content"] == "hello world"


def test_chat_completions_stream(cfg, fake_runtime, fake_llama, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama)
    r = client(cfg, fake_runtime).post("/v1/chat/completions",
                                       json={"model": "x", "stream": True,
                                             "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    body = r.text
    assert '"content":"hello"' in body and '"content":" world"' in body
    assert '"reasoning_content":' in body  # thinking tách khỏi content
    assert body.rstrip().endswith("data: [DONE]")
    deltas = [json.loads(line[5:])["choices"][0]["delta"]
              for line in body.splitlines() if line.startswith("data: {")]
    assert {"reasoning_content": "nghĩ"} in deltas
    assert '"content":null' not in body  # delta content=null bị lọc


def test_chat_non_stream_includes_reasoning(cfg, fake_runtime, fake_llama, monkeypatch):
    monkeypatch.setattr("omni.chat.httpx.Client", lambda **kw: fake_llama)
    r = client(cfg, fake_runtime).post("/v1/chat/completions",
                                       json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    msg = r.json()["choices"][0]["message"]
    assert (msg["content"], msg["reasoning_content"]) == ("hello world", "nghĩ")


def test_chat_stream_skips_null_delta(fake_llama_null):
    from omni import chat as chat_mod

    chunks = [tuple(c) for c in chat_mod._stream(fake_llama_null, "http://fake", {})]
    assert chunks == [("content", "hi")]  # delta content=null không được yield None


def test_tools_search(cfg, fake_runtime, monkeypatch):
    class R:
        def json(self):
            return {"Heading": "Q", "AbstractText": "A", "AbstractURL": "http://x",
                    "RelatedTopics": [{"Text": "t1", "FirstURL": "http://t1"}]}
    monkeypatch.setattr("omni.server.httpx.get", lambda *a, **k: R())
    r = client(cfg, fake_runtime).post("/tools/search", json={"q": "hello"})
    assert r.status_code == 200
    j = r.json()
    assert j["query"] == "hello" and len(j["results"]) == 2
    assert j["results"][0]["url"] == "http://x"


def test_tools_search_empty_q(cfg, fake_runtime):
    assert client(cfg, fake_runtime).post("/tools/search", json={}).status_code == 400


def test_chat_sampling_opts_forwarded(cfg, fake_runtime, monkeypatch):
    import httpx
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    real = httpx.Client  # giữ class gốc: patch omni.chat.httpx.Client cũng đổi httpx.Client
    monkeypatch.setattr("omni.chat.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler)))
    r = client(cfg, fake_runtime).post("/v1/chat/completions", json={
        "model": "x", "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2, "seed": 42, "n_predict": 16, "bogus": 1})
    assert r.status_code == 200
    assert (seen["temperature"], seen["seed"], seen["n_predict"]) == (0.2, 42, 16)
    assert "bogus" not in seen and seen["model"] == "x"


def test_chat_no_opts_means_server_default(cfg, fake_runtime, monkeypatch):
    import httpx
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    real = httpx.Client  # giữ class gốc: patch omni.chat.httpx.Client cũng đổi httpx.Client
    monkeypatch.setattr("omni.chat.httpx.Client",
                        lambda **kw: real(transport=httpx.MockTransport(handler)))
    client(cfg, fake_runtime).post("/v1/chat/completions",
                                   json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    assert set(seen) == {"model", "messages", "stream"}  # không gửi sampling → llama-server mặc định


def test_transcriptions(cfg, fake_runtime, monkeypatch):
    class FakeTr:
        def __init__(self, models_dir, prefer=None):
            pass

        def transcribe(self, path, language=None):
            return "chào bạn"

    monkeypatch.setattr("omni.media.stt.Transcriber", FakeTr)
    r = client(cfg, fake_runtime).post("/v1/audio/transcriptions",
                                       files={"file": ("a.wav", b"RIFF", "audio/wav")},
                                       data={"language": "vi"})
    assert r.json() == {"text": "chào bạn"}


def test_speech(cfg, fake_runtime, monkeypatch):
    class FakeSynth:
        def __init__(self, models_dir):
            pass

        def synthesize(self, text, voice="vi_VN-vais1000-medium"):
            assert text == "xin chào"
            assert voice == "vi_VN-vais1000-medium"  # map từ voice ngắn "vi"
            return b"RIFFfakewav"

    monkeypatch.setattr("omni.media.tts.Synthesizer", FakeSynth)
    r = client(cfg, fake_runtime).post("/v1/audio/speech",
                                       json={"model": "piper", "input": "xin chào", "voice": "vi"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content == b"RIFFfakewav"


def test_videos_understand(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.media.video.understand",
                        lambda path, prompt, tr, chat_fn: {"answer": "a", "transcript": "t", "frames_used": 8})
    r = client(cfg, fake_runtime).post("/v1/videos/understand",
                                       files={"file": ("v.mp4", b"mp4", "video/mp4")},
                                       data={"prompt": "tóm tắt"})
    assert r.json() == {"answer": "a", "transcript": "t", "frames_used": 8}


def test_rag_query(cfg, fake_runtime, monkeypatch):
    monkeypatch.setattr("omni.rag.query",
                        lambda q, name, models_dir, runtime, chat_fn, top_k=6:
                        {"answer": "A [1]", "sources": [{"n": 1, "source": "d.md", "page": None}]})
    r = client(cfg, fake_runtime).post("/v1/rag/query", json={"query": "q", "name": "t"})
    assert r.json()["answer"] == "A [1]"
