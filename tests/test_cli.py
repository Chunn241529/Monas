import pytest

from omni.cli import main


def test_pull_dispatch(cfg, monkeypatch):
    captured = {}
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    monkeypatch.setattr("omni.registry.pull",
                        lambda spec, models_dir, file=None: captured.update(spec=spec, file=file) or
                        {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "d", "pulled_at": "t"})
    assert main(["pull", "org/repo:Q4_K_M", "--file", "a.gguf"]) == 0
    assert captured == {"spec": "org/repo:Q4_K_M", "file": "a.gguf"}


def test_list_dispatch(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    monkeypatch.setattr("omni.registry.list_models",
                        lambda models_dir: [{"spec": "x", "repo": "o/r", "kind": "llm", "size": 5e9}])
    assert main(["list"]) == 0
    assert "x" in capsys.readouterr().out


def test_ask_text_and_image(cfg, monkeypatch, png_file, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    captured = {}
    monkeypatch.setattr("omni.chat.complete",
                        lambda runtime, model, msgs, stream=False: captured.update(msgs=msgs, model=model) or iter(["hi"]))
    assert main(["ask", "what?", "--image", str(png_file)]) == 0
    assert captured["model"] == cfg.default_model
    content = captured["msgs"][0]["content"]
    assert content[0] == {"type": "text", "text": "what?"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "hi" in capsys.readouterr().out


def test_stt_dispatch(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)

    class FakeTr:
        def __init__(self, models_dir, prefer=None):
            pass

        def transcribe(self, path, language=None):
            assert language == "vi"
            return "xin chào"

    monkeypatch.setattr("omni.media.stt.Transcriber", FakeTr)
    assert main(["stt", "a.wav", "--language", "vi"]) == 0
    assert capsys.readouterr().out.strip() == "xin chào"


def test_tts_dispatch(cfg, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)

    class FakeSynth:
        def __init__(self, models_dir):
            pass

        def synthesize(self, text, voice="vi_VN-vais1000-medium"):
            assert voice == "vi_VN-vais1000-medium"  # map từ --voice vi
            return b"wav"

    monkeypatch.setattr("omni.media.tts.Synthesizer", FakeSynth)
    out = tmp_path / "o.wav"
    assert main(["tts", "hi", "-o", str(out), "--voice", "vi"]) == 0
    assert out.read_bytes() == b"wav"


def test_stop_dispatch(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    called = {}
    monkeypatch.setattr("omni.runtime.LlamaRuntime.unload", lambda self, mid=None: called.update(done=True))
    assert main(["stop"]) == 0
    assert called["done"] is True
    assert main(["unload"]) == 0  # alias vẫn chạy


def test_run_oneshot_and_chat_loop(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / "manifest.json").write_text('{"m": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "d", "pulled_at": "t"}}')
    captured = {}
    monkeypatch.setattr("omni.chat.complete",
                        lambda runtime, model, msgs, stream=False: captured.update(model=model, msgs=msgs) or iter(["ok"]))
    assert main(["run", "m", "hi"]) == 0
    assert captured["model"] == "m"
    assert "ok" in capsys.readouterr().out

    # không prompt → chat loop
    monkeypatch.setattr("omni.cli._prompt", lambda t: "exit")
    assert main(["run", "m"]) == 0


def test_repl_history_up_arrow_and_persist(tmp_path):
    """↑ recall trong session + history lưu file cho session sau."""
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.input import create_pipe_input

    from omni import cli as cli_mod

    hist = tmp_path / "history"
    with create_pipe_input() as inp:
        from prompt_toolkit.output import DummyOutput

        s = cli_mod._make_session(hist, input=inp, output=DummyOutput())
        inp.send_text("cau hoi thu nhat\n")
        assert s.prompt("you> ") == "cau hoi thu nhat"
    assert "cau hoi thu nhat" in hist.read_text(encoding="utf-8")

    with create_pipe_input() as inp:  # session mới, file cũ
        import threading
        import time

        from prompt_toolkit.output import DummyOutput

        s = cli_mod._make_session(hist, input=inp, output=DummyOutput())

        def press_up():
            time.sleep(0.3)  # chờ history load xong như user thật
            inp.send_text("\x1b[A\n")

        threading.Thread(target=press_up).start()
        assert s.prompt("you> ") == "cau hoi thu nhat"  # ↑ recall từ session trước


def test_run_requires_pulled_model(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    assert main(["run", "missing"]) == 1
    assert "mn pull missing" in capsys.readouterr().out


def test_rm(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    (cfg.models_dir / "d").mkdir(parents=True)
    (cfg.models_dir / "d" / "a.gguf").write_bytes(b"x")
    (cfg.models_dir / "manifest.json").write_text('{"m": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "d", "pulled_at": "t"}}')  # noqa
    assert main(["rm", "m"]) == 0
    assert not (cfg.models_dir / "d").exists()  # file bị xóa
    assert main(["rm", "m"]) == 1  # xóa lần 2 lỗi


def test_ps_and_show(cfg, monkeypatch, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    monkeypatch.setattr("omni.runtime.LlamaRuntime.status",
                        lambda self: {"running": True, "models": {"m": {"pid": 7, "base_url": "http://127.0.0.1:1"}}})
    assert main(["ps"]) == 0
    out = capsys.readouterr().out
    assert "m" in out and "pid=7" in out

    (cfg.models_dir / "d").mkdir(parents=True)
    (cfg.models_dir / "d" / "a.gguf").write_bytes(b"12345")
    (cfg.models_dir / "manifest.json").write_text('{"m": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "d", "pulled_at": "t"}}')
    assert main(["show", "m"]) == 0
    out = capsys.readouterr().out
    assert "o/r" in out and "a.gguf" in out
    assert main(["show", "missing"]) == 1


def test_index_rag_summary_dispatch(cfg, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    doc = tmp_path / "d.md"
    doc.write_text("nội dung", encoding="utf-8")

    monkeypatch.setattr("omni.rag.build_index",
                        lambda name, paths, models_dir, runtime: {"chunks": 2, "dim": 4})
    assert main(["index", str(doc), "--name", "t"]) == 0
    assert "2 chunks" in capsys.readouterr().out

    monkeypatch.setattr("omni.rag.query",
                        lambda q, name, models_dir, runtime, chat_fn, top_k=6:
                        {"answer": "A [1]", "sources": [{"n": 1, "source": "d.md", "page": 2}]})
    assert main(["rag", "t", "hỏi gì?"]) == 0
    out = capsys.readouterr().out
    assert "A [1]" in out and "d.md tr.2" in out

    monkeypatch.setattr("omni.rag.read_doc", lambda p: [{"text": "x", "source": "d.md", "page": None}])
    monkeypatch.setattr("omni.rag.chunk", lambda pages: [{"text": "x"}])
    monkeypatch.setattr("omni.rag.summarize", lambda chunks, chat_fn, focus=None: "TÓM TẮT")
    assert main(["summary", str(doc), "--focus", "thuế"]) == 0
    assert "TÓM TẮT" in capsys.readouterr().out


def test_alive_does_not_kill_process():
    """os.kill(pid, 0) trên Windows là TerminateProcess — _alive phải probe không phá."""
    import subprocess
    import sys

    from omni.runtime import LlamaRuntime

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert LlamaRuntime._alive(proc.pid) is True  # probe không được kill
        assert LlamaRuntime._alive(proc.pid) is True  # probe lần 2 vẫn sống
    finally:
        proc.kill()
        proc.wait()
    assert LlamaRuntime._alive(proc.pid) is False


def test_spawn_passes_ctx_and_rope(cfg, monkeypatch):
    from omni import runtime as rt_mod

    cfg.ctx_size = 1048576
    cfg.rope_scale = 8
    cfg.kv_cache = "q4_0"
    (cfg.models_dir / "d").mkdir(parents=True)
    (cfg.models_dir / "d" / "a.gguf").write_bytes(b"x")
    (cfg.models_dir / "manifest.json").write_text('{"m": {"repo": "o/r", "kind": "llm", "files": ["a.gguf"], "dest": "d", "pulled_at": "t"}}')
    captured = {}

    class FakeProc:
        pid = 123

        def poll(self):
            return None

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(rt_mod, "find_llama_server", lambda: "llama-server")
    monkeypatch.setattr(rt_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(rt_mod.LlamaRuntime, "_healthy", lambda self, url: True)

    base = rt_mod.LlamaRuntime(cfg).ensure("m", extra_args=("--embeddings", "--pooling", "last"))
    assert base.startswith("http://127.0.0.1:")
    c = captured["cmd"]
    assert c[c.index("--embeddings")] == "--embeddings"
    assert c[c.index("--pooling") + 1] == "last"
    assert c[c.index("--ctx-size") + 1] == "1048576"
    assert c[c.index("--rope-scaling") + 1] == "yarn"
    assert c[c.index("--rope-scale") + 1] == "8"
    assert c[c.index("--cache-type-k") + 1] == "q4_0"
