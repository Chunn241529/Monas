"""FastAPI daemon — OpenAI-compatible API + video endpoint. CLI calls modules in-process, not via HTTP."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse

from omni import auth, chat, rag as rag_mod, registry
from omni.config import Config
from omni.media import stt as stt_mod, tts as tts_mod, video as video_mod
from omni.runtime import LlamaRuntime


def _sse_chunk(model_id: str, content: str) -> str:
    import json

    return "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}, separators=(",", ":")) + "\n\n"


async def _read_limited(file: UploadFile, max_mb: int) -> bytes:
    """Đọc upload không quá max_mb — chặn nhồi file đầy ổ (đọc từng 1MB, vượt là 413)."""
    limit = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, f"file quá lớn (giới hạn {max_mb}MB)")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(cfg: Config, runtime: LlamaRuntime) -> FastAPI:
    app = FastAPI(title="omni")
    auth_on = auth.install(app, cfg)

    @app.get("/health")
    def health() -> dict:
        if auth_on:  # public mode: không lộ pid/base_url nội bộ
            return {"status": "ok"}
        return {"status": "ok", **runtime.status()}

    @app.get("/v1/models")
    def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": r["spec"], "object": "model", "owned_by": r["repo"]} for r in registry.list_models(cfg.models_dir)],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict):
        model_id = body.get("model") or cfg.default_model
        messages = body["messages"]
        if body.get("stream"):
            def gen():
                for tok in chat.complete(runtime, model_id, messages, stream=True):
                    yield _sse_chunk(model_id, tok)
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")
        text = chat.complete(runtime, model_id, messages)
        return {
            "id": "chatcmpl-omni", "object": "chat.completion", "model": model_id,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
        }

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(file: UploadFile = File(...), language: str = Form(None)) -> dict:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(await _read_limited(file, cfg.max_upload_mb))
            tmp = tf.name
        try:
            tr = stt_mod.Transcriber(cfg.models_dir, prefer=cfg.stt_model)
            return {"text": tr.transcribe(tmp, language=language)}
        finally:
            Path(tmp).unlink(missing_ok=True)

    @app.post("/v1/audio/speech")
    def speech(body: dict) -> Response:
        synth = tts_mod.Synthesizer(cfg.models_dir)
        wav = synth.synthesize(body["input"], voice=cfg.voice_name(body.get("voice", "vi")))
        return Response(content=wav, media_type="audio/wav")

    @app.post("/v1/videos/understand")
    async def videos(file: UploadFile = File(...), prompt: str = Form(...)) -> dict:
        suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(await _read_limited(file, cfg.max_upload_mb))
            tmp = tf.name
        try:
            tr = stt_mod.Transcriber(cfg.models_dir, prefer=cfg.stt_model)
            chat_fn = lambda msgs: chat.complete(runtime, cfg.default_model, msgs)  # noqa: E731
            return video_mod.understand(tmp, prompt, tr, chat_fn)
        finally:
            Path(tmp).unlink(missing_ok=True)

    @app.post("/v1/rag/index")
    async def rag_index(file: UploadFile = File(...), name: str = Form("default")) -> dict:
        fname = Path(file.filename or "doc.txt").name
        data = await _read_limited(file, cfg.max_upload_mb)
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / fname
                p.write_bytes(data)
                return rag_mod.build_index(name, [p], cfg.models_dir, runtime)
        except ValueError as e:  # tên index không hợp lệ (traversal)
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)

    @app.post("/v1/rag/query")
    def rag_query(body: dict) -> dict:
        chat_fn = lambda msgs: chat.complete(runtime, body.get("model") or cfg.default_model, msgs)  # noqa: E731
        try:
            return rag_mod.query(body["query"], body.get("name", "default"), cfg.models_dir, runtime,
                                 chat_fn, top_k=body.get("top_k", 6))
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)

    return app


def main(cfg: Config | None = None, port: int | None = None, host: str | None = None,
         tray: bool = False) -> None:
    import uvicorn

    cfg = cfg or Config()
    host = host or cfg.api_host
    if host not in ("127.0.0.1", "localhost", "::1") and not auth.load_keys(cfg.keys_file):
        raise SystemExit(f"từ chối bind {host} khi chưa có API key — chạy `mn key add <user>` trước")
    runtime = LlamaRuntime(cfg)
    app = create_app(cfg, runtime)
    if not tray:
        uvicorn.run(app, host=host, port=port or cfg.api_port)
        return

    # --- tray mode: uvicorn chạy nền, tray ở main thread (tắt hoàn toàn + cập nhật) ---
    import threading

    from omni import tray as tray_mod, updater
    from omni.config import APP_VERSION

    config = uvicorn.Config(app, host=host, port=port or cfg.api_port)
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()

    def _on_exit(icon):
        server.should_exit = True
        try:
            runtime.unload()
        except Exception:
            pass
        try:
            icon.stop()
        except Exception:
            pass

    def _on_update(icon):
        try:
            info = updater.check_update()
            if info.get("error"):
                icon.notify(f"Không kiểm tra được: {info['error']}", "monas")
                return
            if not info.get("available"):
                icon.notify(f"Đã là bản mới nhất (v{info['current']})", "monas")
                return
            if not getattr(sys, "frozen", False):
                icon.notify(f"Có bản mới {info['latest']} — tải installer từ GitHub", "monas")
                return
            icon.notify(f"Đang tải bản {info['latest']}...", "monas")
            dest = Path(tempfile.gettempdir()) / (info.get("asset_name") or "monas-update")
            updater.download(info["asset_url"], dest)
            icon.notify("Đang cập nhật — ứng dụng sẽ khởi động lại", "monas")
            updater.apply_update(dest)
            _on_exit(icon)
        except Exception as e:
            try:
                icon.notify(f"Lỗi cập nhật: {e}", "monas")
            except Exception:
                pass

    tray_mod.run(APP_VERSION, _on_exit, _on_update)
    os._exit(0)  # tắt hoàn toàn sau khi tray dừng (không sót thread/model)
