"""FastAPI daemon — OpenAI-compatible API + video endpoint. CLI calls modules in-process, not via HTTP."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse

from omni import auth, chat, cloud, rag as rag_mod, registry, usage as usage_mod
from omni.config import Config, load_env
from omni.media import stt as stt_mod, tts as tts_mod, video as video_mod
from omni.runtime import LlamaRuntime


def _sse_chunk(model_id: str, delta: dict, finish_reason: str | None = None) -> str:
    body = {
        "id": "chatcmpl-omni", "object": "chat.completion.chunk",
        "created": int(time.time()), "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return "data: " + json.dumps(body, separators=(",", ":"), ensure_ascii=False) + "\n\n"


def _sse_usage(model_id: str, usage: dict) -> str:
    """Chunk usage-only (choices rỗng) — đúng chuẩn khi client xin stream_options.include_usage."""
    body = {
        "id": "chatcmpl-omni", "object": "chat.completion.chunk",
        "created": int(time.time()), "model": model_id, "choices": [], "usage": usage,
    }
    return "data: " + json.dumps(body, separators=(",", ":"), ensure_ascii=False) + "\n\n"


def _wants_usage(body: dict) -> bool:
    return bool((body.get("stream_options") or {}).get("include_usage"))


def _provider_error(e: httpx.HTTPStatusError) -> tuple[int, str]:
    """(status, body) của lỗi provider; response stream chưa đọc thì phải read() trước khi .text."""
    try:
        body = e.response.read().decode("utf-8", "replace")[:300]
    except Exception:  # noqa: BLE001
        body = e.response.reason_phrase
    # detail trả cho client: không lộ host/key của upstream nội bộ
    return e.response.status_code, f"{e.response.status_code} từ model cloud: {body}"


def _user_of(request: Request, cfg: Config) -> str:
    """User đã xác thực (middleware gắn vào request.state); ẩn danh = 'local'."""
    return getattr(request.state, "user", None) or "local"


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
    load_env()  # key provider cloud (server-side .env) — app dựng độc lập cũng phải nạp
    app = FastAPI(title="omni")
    auth_on = auth.install(app, cfg)

    @app.exception_handler(auth.AuthRequired)
    async def _on_auth_required(request: Request, exc: auth.AuthRequired):
        return auth._challenge(str(exc) or "authentication required")

    login_guard = auth.LoginGuard(cfg.login_max_fails, cfg.login_window_sec)
    ip_guard = auth.LoginGuard(20, 60)  # trần theo IP: chặn xoay username (mỗi scrypt ~50ms CPU)

    cloud_limiter = auth.RateLimiter(cfg.rate_limit_per_min)  # quota/rate CHỈ cho model cloud
    gpu = threading.BoundedSemaphore(max(1, cfg.local_concurrency))  # trần suy luận đồng thời trên GPU
    reg_guard = auth.LoginGuard(5, 3600)

    def _require_login(request: Request) -> dict:
        ident = getattr(request.state, "identity", None)
        if not ident:
            raise auth.AuthRequired("chưa đăng nhập — lấy token bằng POST /auth/login")
        return ident

    def _lane(model_id: str | None) -> str:
        """Id công khai của cloud THẮNG tên trùng — model local không thể chiếm id cloud."""
        if model_id and model_id in cloud.public_models():
            return "cloud"
        return "local" if model_id and runtime.is_local(model_id) else "cloud"

    def _check(lane: str, request: Request) -> tuple[str, str]:
        """Qua cổng của ĐÚNG làn → (lane, user); quota/rate 2 làn không bao giờ trộn."""
        if lane == "local" and not cfg.local_serve:
            raise HTTPException(404, "model local không chạy trên server này — cài monas trên máy bạn rồi "
                                     "`mn pull` (local miễn phí, không tính token)")
        if lane == "local":
            return "local", _user_of(request, cfg)  # end-user: local luôn mở, không đếm token
        if lane == "cloud" and cloud.mode() == "relay":
            # máy end user: token server chủ đi kèm request, hoặc token đã lưu bằng `mn login`
            if not (getattr(request.state, "token", "") or cloud.client_token()):
                raise auth.AuthRequired("model cloud cần đăng nhập — tạo tài khoản/token tại https://monas.io.vn "
                                        "rồi `mn login -u <user> --url https://monas.io.vn`; "
                                        "request cloud tính token theo bảng giá trên web")
            return "cloud", "relay"
        ident = _require_login(request)
        limiter = local_limiter if lane == "local" else cloud_limiter
        cap = ident["local_quota_per_day"] if lane == "local" else ident["quota_per_day"]
        why = limiter.check(f"{lane}:{ident['user']}", cap)  # khoá theo lane → chung token vẫn tách sổ
        if why == "rate":
            raise HTTPException(429, f"rate limit ({lane}) — thử lại sau", headers={"Retry-After": "60"})
        if why == "quota":
            raise HTTPException(429, f"hết quota {lane} hôm nay — liên hệ admin nâng quota")
        return lane, ident["user"]

    def _gate_local(request: Request) -> str:
        """Endpoint GPU không theo model id (STT/TTS/RAG index) → luật y hệt làn local."""
        if not cfg.local_serve:
            raise HTTPException(404, "STT/TTS/RAG chỉ chạy trên bản cài monas local, không có trên API cloud")
        return _user_of(request, cfg)  # local: mở, miễn phí

    def _gpu_acquire() -> None:
        """Slot GPU có hạn (mặc định 1) — chặn bão request đè VRAM; chờ tối đa local_wait_sec."""
        if not gpu.acquire(timeout=cfg.local_wait_sec):
            raise HTTPException(503, "GPU đang bận — thử lại sau", headers={"Retry-After": "15"})

    @app.post("/auth/login")
    def login(body: dict, request: Request) -> dict:
        name = str(body.get("username") or "").strip()
        ip = request.client.host if request.client else ""
        who = f"{name}|{ip}"
        wait = login_guard.wait(who) or ip_guard.wait(ip)
        if wait:
            raise HTTPException(429, f"quá nhiều lần thử sai — chờ {wait}s", headers={"Retry-After": str(wait)})
        u = auth.load_accounts(cfg.accounts_file)["users"].get(name)
        ok = auth.verify_password(str(body.get("password") or ""), u["pw"]) if u else auth.dummy_verify("")
        if not u or u.get("disabled") or not ok:
            login_guard.fail(who)
            ip_guard.fail(ip)
            raise auth.AuthRequired("tên đăng nhập hoặc mật khẩu không đúng")
        login_guard.ok(who)
        token = auth.issue_token(cfg.accounts_file, name, cfg.token_ttl_days)
        return {"access_token": token, "token_type": "bearer", "expires_in": cfg.token_ttl_days * 86400,
                "user": {"name": name, "quota_per_day": u.get("quota_per_day", cfg.default_quota_per_day)}}

    @app.get("/auth/me")
    def me(request: Request) -> dict:
        return _require_login(request)

    @app.post("/auth/logout")
    def logout(request: Request) -> dict:
        token = getattr(request.state, "token", "")
        if not token or not auth.revoke_token(cfg.accounts_file, token):
            raise auth.AuthRequired("token không hợp lệ hoặc đã thu hồi")
        return {"ok": True}

    @app.post("/auth/register")
    def register(body: dict, request: Request) -> dict:
        ip = request.client.host if request.client else ""
        wait = reg_guard.wait(ip)
        if wait:
            raise HTTPException(429, f"quá nhiều đăng ký — chờ {wait}s", headers={"Retry-After": str(wait)})
        code = os.environ.get("MONAS_REGISTER_CODE", "")
        if code and str(body.get("code") or "") != code:
            reg_guard.fail(ip)
            raise HTTPException(403, "mã mời không đúng")
        name = str(body.get("username") or "").strip()
        try:
            auth.add_user(cfg.accounts_file, name, str(body.get("password") or ""), cfg.register_quota_per_day)
        except (ValueError, RuntimeError) as e:
            reg_guard.fail(ip)
            raise HTTPException(400, str(e))
        token = auth.issue_token(cfg.accounts_file, name, cfg.token_ttl_days, label="register")
        return {"access_token": token, "token_type": "bearer", "expires_in": cfg.token_ttl_days * 86400,
                "user": {"name": name, "quota_per_day": cfg.register_quota_per_day}}

    @app.get("/auth/tokens")
    def tokens_list(request: Request) -> dict:
        return {"tokens": auth.list_tokens(cfg.accounts_file, _require_login(request)["user"])}

    @app.post("/auth/tokens")
    def tokens_create(body: dict, request: Request) -> dict:
        ident = _require_login(request)
        tok = auth.issue_token(cfg.accounts_file, ident["user"], cfg.token_ttl_days,
                               label=str(body.get("label") or ""))
        return {"access_token": tok, "token_type": "bearer", "expires_in": cfg.token_ttl_days * 86400}

    @app.delete("/auth/tokens/{token_id}")
    def tokens_revoke(token_id: str, request: Request) -> dict:
        ident = _require_login(request)
        if not auth.revoke_token_id(cfg.accounts_file, ident["user"], token_id):
            raise HTTPException(404, "không thấy token")
        return {"ok": True}

    @app.get("/auth/usage")
    def my_usage(request: Request, days: int = 7) -> dict:
        ident = _require_login(request)
        rows = []
        for r in usage_mod.report(cfg.usage_file, days=days, user=ident["user"]):
            buy = cloud.cost(r["model"], r["prompt"], r["completion"], r["cached"]) or 0.0
            rows.append({k: r[k] for k in ("day", "model", "requests", "prompt", "completion", "cached")}
                        | {"cost": round(buy, 6),
                           "price": round(buy * cloud.markup(r["model"], cfg.cloud_markup), 6)})
        return {"days": days, "user": ident["user"], "quota_per_day": ident["quota_per_day"], "rows": rows}

    @app.get("/", include_in_schema=False)
    @app.get("/login", include_in_schema=False)
    def home() -> RedirectResponse:
        """Web tài khoản là service riêng (Rust `webd`) — một nguồn UI, không nhân đôi."""
        from omni.config import web_url

        return RedirectResponse(web_url(), status_code=307)

    @app.get("/health")
    def health() -> dict:
        from omni import updater

        p = updater.pending()
        upd = {"available": True, "latest": p.get("latest"), "ready": True} if p else {"available": False}
        if auth_on:  # public mode: không lộ pid/base_url nội bộ, nhưng vẫn báo có bản mới
            return {"status": "ok", "update": upd}
        return {"status": "ok", **runtime.status(), "update": upd}

    @app.get("/v1/models")
    def models() -> dict:
        data = [{"id": r["spec"], "object": "model", "owned_by": r["repo"]}
                for r in (registry.list_models(cfg.models_dir) if cfg.local_serve else [])]
        # cloud: chỉ id công khai (1 id/hạng); chuỗi nguồn dự phòng ẩn phía sau
        data += [{"id": m, "object": "model", "owned_by": "cloud"} for m in cloud.public_models()]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict, request: Request):
        model_id = body.get("model") or cfg.default_model
        lane, user = _check(_lane(model_id), request)
        messages = body["messages"]
        if lane == "cloud":
            try:
                cloud.require()  # thiếu key 9router → 400 ngay, không để stream chết giữa đường
            except RuntimeError as e:
                raise HTTPException(400, str(e))
        tok = (getattr(request.state, "token", "") or None) if lane == "cloud" else None
        if lane == "local":
            _gpu_acquire()  # local = GPU của server, có slot
        if body.get("stream"):
            def gen():
                meta: dict = {}
                try:
                    for kind, part in chat.complete(runtime, model_id, messages, stream=True,
                                                    opts=body, meta=meta, token=tok):
                        if kind == chat.FINISH:
                            yield _sse_chunk(model_id, {}, part)
                        elif kind == chat.TOOL_CALLS:
                            yield _sse_chunk(model_id, {"tool_calls": json.loads(part)})
                        else:
                            key = "reasoning_content" if kind == chat.THINKING else "content"
                            yield _sse_chunk(model_id, {key: part})
                except httpx.HTTPStatusError as e:  # provider cloud lỗi giữa stream
                    code, msg = _provider_error(e)
                    yield "data: " + json.dumps({"error": {"code": code, "message": msg}},
                                                ensure_ascii=False) + "\n\n"
                finally:
                    usage_mod.record(cfg.usage_file, user, model_id, meta.get("usage"))
                    if lane == "local":
                        gpu.release()
                if meta.get("usage") and _wants_usage(body):
                    yield _sse_usage(model_id, meta["usage"])
                yield "data: [DONE]\n\n"
            try:
                return StreamingResponse(gen(), media_type="text/event-stream")
            except BaseException:
                gpu.release()
                raise

        meta: dict = {}
        try:
            text = chat.complete(runtime, model_id, messages, opts=body, meta=meta, token=tok)
        except httpx.HTTPStatusError as e:  # provider cloud từ chối → giữ mã lỗi thật
            code, msg = _provider_error(e)
            # relay: 401/402/403/429 của server chủ phải về đúng mã (hết quota ≠ lỗi gateway)
            raise HTTPException(code if cloud.mode() == "relay" and code < 500 else 502, msg)
        finally:
            if lane == "local":
                gpu.release()
        usage_mod.record(cfg.usage_file, user, model_id, meta.get("usage"))
        message = {"role": "assistant", "content": text}
        if meta.get("reasoning_content"):  # thinking model → reasoning_content, không trộn vào content
            message["reasoning_content"] = meta["reasoning_content"]
        if meta.get("tool_calls"):
            message["tool_calls"] = meta["tool_calls"]
        out = {
            "id": "chatcmpl-omni", "object": "chat.completion", "model": model_id,
            "choices": [{"index": 0, "finish_reason": meta.get("finish_reason") or "stop",
                         "message": message}],
        }
        if meta.get("usage"):
            out["usage"] = meta["usage"]
        return out

    @app.post("/v1/embeddings")
    def embeddings(body: dict, request: Request):
        model_id = body.get("model") or cfg.embed_model
        lane, user = _check(_lane(model_id), request)
        inp = body["input"]
        if isinstance(inp, str):
            inp = [inp]
        if lane == "local":
            _gpu_acquire()
        try:
            res = chat.embed(runtime, model_id, inp)
        finally:
            if lane == "local":
                gpu.release()
        usage_mod.record(cfg.usage_file, user, model_id, res.get("usage"), kind="embed")
        return {
            "object": "list", "model": model_id,
            "data": [{"object": "embedding", "index": i, "embedding": d["embedding"]}
                     for i, d in enumerate(res["data"])],
            "usage": res.get("usage") or {},
        }

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request, file: UploadFile = File(...), language: str = Form(None)) -> dict:
        _gate_local(request)  # STT = model local trên GPU
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(await _read_limited(file, cfg.max_upload_mb))
            tmp = tf.name
        _gpu_acquire()
        try:
            tr = stt_mod.Transcriber(cfg.models_dir, prefer=cfg.stt_model)
            return {"text": tr.transcribe(tmp, language=language)}
        finally:
            gpu.release()
            Path(tmp).unlink(missing_ok=True)

    @app.post("/v1/audio/speech")
    def speech(body: dict, request: Request) -> Response:
        _gate_local(request)
        text = str(body.get("input") or "")
        if len(text) > 4000:  # chặn đốt GPU bằng văn bản khổng lồ
            raise HTTPException(413, "input quá dài (tối đa 4000 ký tự)")
        _gpu_acquire()
        try:
            synth = tts_mod.Synthesizer(cfg.models_dir)
            wav = synth.synthesize(text, voice=cfg.voice_name(body.get("voice", "vi")))
        finally:
            gpu.release()
        return Response(content=wav, media_type="audio/wav")

    def _metered_chat(model_id: str, user: str, opts: dict | None = None, token: str | None = None,
                      bill: bool = False):
        """chat_fn cho media/RAG: chỉ ghi token + cost khi model làn cloud (local miễn phí)."""
        def fn(msgs):
            meta: dict = {}
            text = chat.complete(runtime, model_id, msgs, opts=opts, meta=meta, token=token)
            if bill:
                usage_mod.record(cfg.usage_file, user, model_id, meta.get("usage"))
            return text
        return fn

    @app.post("/v1/videos/understand")
    async def videos(request: Request, file: UploadFile = File(...), prompt: str = Form(...)) -> dict:
        suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(await _read_limited(file, cfg.max_upload_mb))
            tmp = tf.name
        lane, user = _check(_lane(cfg.default_model), request)  # video hiểu bằng model chat mặc định
        _gpu_acquire()  # STT local luôn chạy trên GPU của server
        try:
            tr = stt_mod.Transcriber(cfg.models_dir, prefer=cfg.stt_model)
            chat_fn = _metered_chat(cfg.default_model, user, bill=lane == "cloud",
                                    token=(getattr(request.state, "token", "") or None) if lane == "cloud" else None)
            return video_mod.understand(tmp, prompt, tr, chat_fn)
        finally:
            gpu.release()
            Path(tmp).unlink(missing_ok=True)

    @app.post("/v1/rag/index")
    async def rag_index(request: Request, file: UploadFile = File(...), name: str = Form("default")) -> dict:
        _gate_local(request)  # embed + đọc file trên GPU/đĩa của server
        fname = Path(file.filename or "doc.txt").name
        data = await _read_limited(file, cfg.max_upload_mb)
        _gpu_acquire()
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / fname
                p.write_bytes(data)
                return rag_mod.build_index(name, [p], cfg.models_dir, runtime)
        except ValueError as e:  # tên index không hợp lệ (traversal)
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        finally:
            gpu.release()

    @app.post("/v1/rag/query")
    def rag_query(body: dict, request: Request):
        model_id = body.get("model") or cfg.default_model
        lane, user = _check(_lane(model_id), request)  # RAG dùng model nào thì theo làn model đó
        chat_fn = _metered_chat(model_id, user, opts=body, bill=lane == "cloud",
                                token=(getattr(request.state, "token", "") or None) if lane == "cloud" else None)
        if lane == "local":
            _gpu_acquire()
        try:
            return rag_mod.query(body["query"], body.get("name", "default"), cfg.models_dir, runtime,
                                 chat_fn, top_k=body.get("top_k", 6))
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        finally:
            if lane == "local":
                gpu.release()

    @app.post("/tools/search")
    def tools_search(body: dict) -> dict:
        """Tool "Tìm web" của chat web: DuckDuckGo Instant Answer (JSON, không key, không dependency mới)."""
        q = str(body.get("q") or body.get("query") or "").strip()
        if not q:
            raise HTTPException(400, "thiếu q")
        try:
            r = httpx.get("https://api.duckduckgo.com/",
                          params={"q": q, "format": "json", "no_html": 1, "skip_disambig": 1},
                          timeout=10)
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise HTTPException(502, f"tìm web lỗi: {e}")
        out = []
        if data.get("AbstractText"):
            out.append({"title": data.get("Heading") or q, "text": data["AbstractText"],
                        "url": data.get("AbstractURL", "")})
        for t in (data.get("RelatedTopics") or [])[:6]:
            if isinstance(t, dict) and t.get("Text"):
                out.append({"title": str(t["Text"])[:80], "text": t["Text"], "url": t.get("FirstURL", "")})
        if not out:
            out.append({"title": q, "text": "không có kết quả tức thì", "url": ""})
        return {"query": q, "results": out[:8]}

    return app


_WEBD_PROC = None


def _spawn_webd(cfg: Config, host: str, port: int | None) -> None:
    """Chạy kèm web tài khoản (Rust). Đã có ai nghe sẵn (healthz ok) thì thôi."""
    global _WEBD_PROC
    from omni.config import find_webd

    from omni.config import web_url

    url = web_url()
    try:
        if httpx.get(f"{url}/healthz", timeout=1).status_code == 200:
            return
    except httpx.HTTPError:
        pass
    exe = find_webd()
    if not exe:
        return
    env = dict(os.environ)
    env["MONAS_HOME"] = str(Path(cfg.accounts_file).parent)
    # máy end user (relay): UI tài khoản trỏ về server chủ; máy chủ: daemon local
    env["MONAS_API_URL"] = (cloud.cloud_url() if cloud.mode() == "relay"
                            else f"http://{host}:{port or cfg.api_port}")
    env.setdefault("MONAS_WEB_ADDR", "127.0.0.1:8095")
    try:
        env["MONAS_PARENT_WATCH"] = "1"
        _WEBD_PROC = subprocess.Popen([str(exe)], env=env, stdin=subprocess.PIPE)
        import atexit

        atexit.register(lambda: _WEBD_PROC and _WEBD_PROC.poll() is None and _WEBD_PROC.terminate())
        try:
            from omni.runtime import _assign_to_job

            _assign_to_job(_WEBD_PROC)
        except Exception:
            pass
    except OSError:
        _WEBD_PROC = None


def main(cfg: Config | None = None, port: int | None = None, host: str | None = None,
         tray: bool = False) -> None:
    import uvicorn

    cfg = cfg or Config()
    host = host or cfg.api_host
    if host not in ("127.0.0.1", "localhost", "::1") and not auth.has_accounts(cfg):
        raise SystemExit(f"từ chối bind {host} khi chưa có tài khoản/API key — "
                         f"chạy `mn user add <tên>` hoặc `mn key add <user>` trước")
    from omni import autoupdate

    if autoupdate.apply_pending():  # bản mới đã tải sẵn → thoát để helper cài rồi tự chạy lại
        raise SystemExit(0)
    runtime = LlamaRuntime(cfg)
    app = create_app(cfg, runtime)
    _spawn_webd(cfg, host, port)
    autoupdate.start(cfg)  # kiểm tra/tải bản mới chạy nền
    if not tray:
        uvicorn.run(app, host=host, port=port or cfg.api_port)
        return

    # --- tray mode: uvicorn chạy nền, tray ở main thread (tắt hoàn toàn + cập nhật) ---
    import threading

    from omni import tray as tray_mod, updater
    from omni.config import APP_VERSION

    try:
        import pystray  # noqa: F401 — kiểm tra extra [tray] trước khi khởi động
    except ImportError:
        print("thiếu tray icon — chạy headless. Cài: pip install monas-ai[tray]")
        uvicorn.run(app, host=host, port=port or cfg.api_port)
        return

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
