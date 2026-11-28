"""monas CLI — mọi lệnh media chạy in-process; `serve` là daemon cho app ngoài."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from omni import auth, chat, registry
from omni.config import Config, bundle_bin
from omni.runtime import LlamaRuntime


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mn")
    sub = p.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--host", default=None, help="mặc định 127.0.0.1; bind public cần API key")
    serve.add_argument("--tray", action=argparse.BooleanOptionalAction, default=True,
                       help="hiện tray icon (tắt hoàn toàn + cập nhật); --no-tray để chạy headless")
    sub.add_parser("list")
    pull = sub.add_parser("pull")
    pull.add_argument("spec", help="alias | org/repo | org/repo:QUANT")
    pull.add_argument("--file", help="chỉ định thẳng file trong repo")
    run = sub.add_parser("run")
    run.add_argument("model")
    run.add_argument("prompt", nargs="?")
    rm = sub.add_parser("rm")
    rm.add_argument("model")
    sub.add_parser("ps")
    show = sub.add_parser("show")
    show.add_argument("model")
    stop = sub.add_parser("stop", aliases=["unload"])
    stop.add_argument("model", nargs="?")
    key = sub.add_parser("key")
    key_sub = key.add_subparsers(dest="key_cmd", required=True)
    key_add = key_sub.add_parser("add")
    key_add.add_argument("user")
    key_add.add_argument("--quota", type=int, default=None, help="request/ngày (mặc định theo config)")
    key_sub.add_parser("list")
    key_rm = key_sub.add_parser("rm")
    key_rm.add_argument("user_or_key")
    tun = sub.add_parser("tunnel")
    tun.add_argument("--port", type=int, default=None)
    tun.add_argument("--token", default=None, help="named tunnel token (hoặc MONAS_TUNNEL_TOKEN); thiếu = quick tunnel")
    upd = sub.add_parser("update")
    upd.add_argument("--check", action="store_true", help="chỉ kiểm tra bản mới, không cài")
    idx = sub.add_parser("index")
    idx.add_argument("path", help="file hoặc thư mục (.txt/.md/.pdf)")
    idx.add_argument("--name")
    rg = sub.add_parser("rag")
    rg.add_argument("name")
    rg.add_argument("question")
    rg.add_argument("--top-k", type=int, default=6)
    rg.add_argument("--model")
    summ = sub.add_parser("summary")
    summ.add_argument("path")
    summ.add_argument("--focus")
    summ.add_argument("--model")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--image")
    ask.add_argument("--model")
    sub.add_parser("chat")
    vid = sub.add_parser("video")
    vid.add_argument("path")
    vid.add_argument("question")
    stt = sub.add_parser("stt")
    stt.add_argument("file")
    stt.add_argument("--language")
    tts = sub.add_parser("tts")
    tts.add_argument("text")
    tts.add_argument("-o", "--out", required=True)
    tts.add_argument("--voice", default="vi", help="vi | en | <tên piper voice>")
    sub.add_parser("voice")
    return p


def _stream_print(runtime, model_id: str, msgs: list) -> str:
    reply = []
    for tok in chat.complete(runtime, model_id, msgs, stream=True):
        print(tok, end="", flush=True)
        reply.append(tok)
    print()
    return "".join(reply)


_HIST = Path.home() / ".omni" / "history"
_SESSION = None


def _make_session(hist: Path, input=None, output=None):
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory

    hist.parent.mkdir(parents=True, exist_ok=True)
    return PromptSession(history=FileHistory(str(hist)), input=input, output=output)


def _prompt(text: str) -> str:
    # ponytail: input() trên Windows không có readline — prompt_toolkit cho ↑/↓ history + lưu file
    global _SESSION
    if _SESSION is None:
        try:
            _SESSION = _make_session(_HIST)
        except Exception:  # không có console buffer thật (pipe/mintty) → fallback
            _SESSION = False
    if _SESSION is False:
        return input(text)
    return _SESSION.prompt(text)


def _chat_loop(runtime, model_id: str) -> int:
    msgs: list = []
    while True:
        try:
            q = _prompt("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in ("exit", "quit"):
            return 0
        if not q:
            continue
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": _stream_print(runtime, model_id, msgs)})


def main(argv: list[str] | None = None) -> int:
    b = bundle_bin()
    if b:  # bộ cài: ffmpeg + llama-server nằm cạnh binary
        os.environ["PATH"] = f"{b}{os.pathsep}" + os.environ.get("PATH", "")
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["serve"]  # không có lệnh → khởi động app (serve + tray)
    args = build_parser().parse_args(argv)
    cfg = Config()

    if args.cmd == "serve":
        from omni import server

        server.main(cfg, port=args.port, host=args.host, tray=args.tray)
        return 0
    if args.cmd == "tunnel":
        from omni import tunnel as tunnel_mod

        return tunnel_mod.run(cfg, port=args.port, token=args.token)
    if args.cmd == "update":
        from omni import updater

        info = updater.check_update()
        if info.get("error"):
            print(f"Không kiểm tra được cập nhật: {info['error']}")
            return 1
        if not info.get("available"):
            print(f"Đã là bản mới nhất (v{info['current']})")
            return 0
        print(f"Có bản mới: v{info['current']} → {info['latest']}  ({info.get('asset_name')})")
        if args.check:
            return 0
        if not getattr(sys, "frozen", False):
            print("Chạy từ source — không tự cập nhật. Tải installer từ GitHub Releases.")
            return 0
        upd_dir = Path.home() / ".omni" / "updates"
        upd_dir.mkdir(parents=True, exist_ok=True)
        dest = upd_dir / (info.get("asset_name") or "monas-update")
        print(f"Đang tải {info.get('asset_name')}...")
        updater.download(info["asset_url"], dest)
        if updater.apply_update(dest):
            print("Đã tải. Ứng dụng sẽ tắt và tự cập nhật.")
        else:
            print(f"Đã tải về {dest} — chạy file đó để cập nhật.")
        return 0
    if args.cmd == "key":
        if args.key_cmd == "add":
            key = auth.add_key(cfg.keys_file, args.user, args.quota or cfg.default_quota_per_day)
            print(f"ok user={args.user} quota={args.quota or cfg.default_quota_per_day}/ngày")
            print(key)
            return 0
        if args.key_cmd == "list":
            keys = auth.load_keys(cfg.keys_file)
            if not keys:
                print("(trống) — local mode, không auth")
            for k, e in keys.items():
                print(f"{k}  user={e.get('user')}  quota={e.get('quota_per_day')}/ngày")
            return 0
        if args.key_cmd == "rm":
            if auth.remove_key(cfg.keys_file, args.user_or_key):
                print("ok")
                return 0
            print(f"không thấy key/user {args.user_or_key!r}")
            return 1
    if args.cmd == "pull":
        entry = registry.pull(args.spec, cfg.models_dir, file=args.file)
        print(f"ok {entry['repo']} → {cfg.models_dir / entry['dest']} ({', '.join(entry['files'])})")
        return 0
    if args.cmd == "list":
        rows = registry.list_models(cfg.models_dir)
        if not rows:
            print("(trống) — thử: mn pull whisper-small")
        for r in rows:
            print(f"{r['spec']:<40} {r['kind']:<4} {r['size'] / 1e9:7.2f}GB  {r['repo']}")
        return 0

    runtime = LlamaRuntime(cfg)

    if args.cmd in ("stop", "unload"):
        st = runtime.status()["models"]
        if args.model and args.model not in st:
            print(f"{args.model!r} không đang chạy")
            return 1
        runtime.unload(args.model)
        print("ok")
        return 0
    if args.cmd == "ps":
        st = runtime.status()["models"]
        if not st:
            print("(không có model nào đang chạy)")
        for mid, e in st.items():
            print(f"{mid:<24} pid={e['pid']}  {e['base_url']}")
        return 0
    if args.cmd == "show":
        e = registry.manifest(cfg.models_dir).get(args.model)
        if not e:
            print(f"model {args.model!r} chưa pull — `mn pull {args.model}`")
            return 1
        dest = cfg.models_dir / e["dest"]
        print(f"model    {args.model}")
        print(f"repo     {e['repo']}")
        print(f"kind     {e['kind']}")
        print(f"pulled   {e['pulled_at']}")
        for f in e["files"]:
            p = dest / f
            print(f"file     {f}  {p.stat().st_size / 1e9:.2f}GB" if p.exists() else f"file     {f}  (thiếu)")
        return 0
    if args.cmd == "rm":
        if args.model in runtime.status()["models"]:
            runtime.unload(args.model)
        try:
            entry = registry.remove(args.model, cfg.models_dir)
        except RuntimeError as e:
            print(e)
            return 1
        print(f"đã xóa {args.model} ({', '.join(entry['files'])})")
        return 0
    if args.cmd == "index":
        from omni import rag as rag_mod

        p = Path(args.path)
        paths = ([f for f in sorted(p.rglob("*")) if f.suffix.lower() in (".txt", ".md", ".pdf")]
                 if p.is_dir() else [p])
        if not paths:
            print(f"không có file .txt/.md/.pdf trong {p}")
            return 1
        res = rag_mod.build_index(args.name or p.stem, paths, cfg.models_dir, runtime)
        print(f"ok index {res['chunks']} chunks ({res['dim']}d) từ {len(paths)} file")
        return 0
    if args.cmd == "rag":
        from omni import rag as rag_mod

        chat_fn = lambda msgs: chat.complete(runtime, args.model or cfg.default_model, msgs)  # noqa: E731
        res = rag_mod.query(args.question, args.name, cfg.models_dir, runtime, chat_fn, top_k=args.top_k)
        print(res["answer"])
        print("\n[sources]")
        for s in res["sources"]:
            loc = f" tr.{s['page']}" if s.get("page") else ""
            print(f"  [{s['n']}] {s['source']}{loc}")
        return 0
    if args.cmd == "summary":
        from omni import rag as rag_mod

        chunks = rag_mod.chunk(rag_mod.read_doc(Path(args.path)))
        chat_fn = lambda msgs: chat.complete(runtime, args.model or cfg.default_model, msgs)  # noqa: E731
        print(rag_mod.summarize(chunks, chat_fn, focus=args.focus))
        return 0
    if args.cmd == "run":
        if args.model not in registry.manifest(cfg.models_dir):
            print(f"model {args.model!r} chưa pull — chạy `mn pull {args.model}` trước")
            return 1
        if args.prompt:
            _stream_print(runtime, args.model, [{"role": "user", "content": args.prompt}])
        else:
            _chat_loop(runtime, args.model)
        return 0
    if args.cmd == "ask":
        content: list | str = args.question
        if args.image:
            from omni.media import to_data_uri

            content = [
                {"type": "text", "text": args.question},
                {"type": "image_url", "image_url": {"url": to_data_uri(args.image)}},
            ]
        msgs = [{"role": "user", "content": content}]
        _stream_print(runtime, args.model or cfg.default_model, msgs)
        return 0
    if args.cmd == "chat":
        return _chat_loop(runtime, cfg.default_model)
    if args.cmd == "video":
        from omni.media import video as video_mod
        from omni.media.stt import Transcriber

        tr = Transcriber(cfg.models_dir, prefer=cfg.stt_model)
        chat_fn = lambda msgs: chat.complete(runtime, cfg.default_model, msgs)  # noqa: E731
        res = video_mod.understand(args.path, args.question, tr, chat_fn)
        print(res["answer"])
        print(f"\n[transcript] {res['transcript']}")
        print(f"[frames_used] {res['frames_used']}")
        return 0
    if args.cmd == "stt":
        from omni.media.stt import Transcriber

        tr = Transcriber(cfg.models_dir, prefer=cfg.stt_model)
        print(tr.transcribe(args.file, language=args.language))
        return 0
    if args.cmd == "tts":
        from omni.media.tts import Synthesizer

        synth = Synthesizer(cfg.models_dir)
        wav = synth.synthesize(args.text, voice=cfg.voice_name(args.voice))
        Path(args.out).write_bytes(wav)
        print(f"ok → {args.out}")
        return 0
    if args.cmd == "voice":
        from omni.voice import voice_loop

        voice_loop(cfg, runtime)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
