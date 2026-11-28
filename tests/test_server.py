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
    assert body.rstrip().endswith("data: [DONE]")


def test_chat_stream_skips_null_delta(fake_llama_null):
    from omni import chat as chat_mod

    tokens = list(chat_mod._stream(fake_llama_null, "http://fake", {}))
    assert tokens == ["hi"]  # delta content=null không được yield None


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
