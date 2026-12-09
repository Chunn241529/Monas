"""monas CLI — mọi lệnh media chạy in-process; `serve` là daemon cho app ngoài."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

from omni import auth, chat, cloud, registry, usage as usage_mod
from omni.config import APP_VERSION, DIST_NAME, Config, bundle_bin, load_env
from omni.runtime import LlamaRuntime


# lệnh chỉ dùng cho backend server chủ — vẫn chạy được, ẩn khỏi -h để end-user đỡ rối
HIDDEN = {"user", "key", "tunnel", "usage"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mn",
        add_help=False,
        description="monas — AI đa phương thức chạy local (llama.cpp): chat, ảnh, video, "
                    "giọng nói, RAG. Model và dữ liệu không rời khỏi máy.\n"
                    "Xem tuỳ chọn của từng lệnh: mn <lệnh> --help",
        epilog="\n".join([
            "Bắt đầu nhanh:",
            "  mn pull gemma-3-4b          # tải model chat (kèm projector cho ảnh)",
            "  mn ask \"xin chào\"          # hỏi một câu",
            "  mn chat                    # chat nhiều lượt",
            "  mn serve                   # server API http://127.0.0.1:8090/v1",
            "",
            "Nhóm lệnh:",
            "  model   list · pull · rm · show · create · cp · ps · stop",
            "  hỏi đáp ask · chat · run",
            "  media   video · stt · tts · voice",
            "  tài liệu index · rag · summary",
            "  khác    serve · login · update",
            "",
            "Tài liệu: https://github.com/Chunn241529/Monas  ·  Web: https://monas.io.vn",
        ]),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-h", "--help", action="help", help="xem trợ giúp")
    p.add_argument("-V", "--version", action="version", version=f"mn {APP_VERSION}",
                   help="in phiên bản rồi thoát")
    p._positionals.title = "lệnh (mn <lệnh> --help để xem tuỳ chọn)"  # noqa: SLF001
    p._optionals.title = "tuỳ chọn chung"  # noqa: SLF001
    sub = p.add_subparsers(dest="cmd", required=False, metavar="<lệnh>")

    # --- server ---
    serve = sub.add_parser("serve", help="chạy server API local (mặc định 127.0.0.1:8090)")
    serve.add_argument("--port", type=int, default=None,
                       help="cổng (mặc định 8090)")
    serve.add_argument("--host", default=None,
                       help="địa chỉ bind (mặc định 127.0.0.1); bind public cần tài khoản trước")
    serve.add_argument("--tray", action=argparse.BooleanOptionalAction, default=True,
                       help="hiện tray icon (tắt hoàn toàn + cập nhật); --no-tray để chạy headless")

    # --- model ---
    lst = sub.add_parser("list", help="model đã pull về máy (+ model cloud khả dụng)")
    lst.add_argument("--all", action="store_true", help="hiện cả id nguồn nội bộ của gateway")
    pull = sub.add_parser("pull", help="tải model từ HuggingFace")
    pull.add_argument("spec", metavar="<model>", help="alias | org/repo | org/repo:QUANT (vd gemma-3-4b)")
    pull.add_argument("--file", help="chỉ định thẳng tên file trong repo (bỏ qua dò quant)")
    run = sub.add_parser("run", help="chạy model: 1 câu hỏi, hoặc chat nếu không có prompt")
    run.add_argument("model", metavar="<model>", help="model đã pull (tự tải nếu chưa có)")
    run.add_argument("prompt", nargs="?", help="câu hỏi; bỏ trống = mở chat với model đó")
    rm = sub.add_parser("rm", help="xóa model (giữ file nếu model khác dùng chung)")
    rm.add_argument("model", metavar="<model>", help="tên model cần xóa")
    crt = sub.add_parser("create", help="tạo model từ Modelfile (FROM model đã pull)")
    crt.add_argument("name", metavar="<tên>", help="tên model mới")
    crt.add_argument("-f", "--file", default="Modelfile",
                     help="file Modelfile (mặc định ./Modelfile; - = đọc stdin)")
    cp = sub.add_parser("cp", aliases=["copy"], help="nhân bản model đã pull (không tải lại, không copy file)")
    cp.add_argument("src", metavar="<nguồn>", help="model gốc")
    cp.add_argument("dst", metavar="<đích>", help="tên model mới")
    sub.add_parser("ps", help="model đang chạy (pid + địa chỉ)")
    show = sub.add_parser("show", help="chi tiết model (Modelfile, file, params)")
    show.add_argument("model", metavar="<model>", help="model đã pull")
    stop = sub.add_parser("stop", aliases=["unload"], help="dừng model đang chạy, giải phóng RAM/VRAM")
    stop.add_argument("model", nargs="?", metavar="<model>", help="bỏ trống = dừng tất cả")

    # --- auth / cloud ---
    usr = sub.add_parser("user", help=argparse.SUPPRESS)
    usr_sub = usr.add_subparsers(dest="user_cmd", required=True)
    usr_add = usr_sub.add_parser("add")
    usr_add.add_argument("name")
    usr_add.add_argument("--quota", type=int, default=None, help="request cloud/ngày (mặc định theo config)")
    usr_add.add_argument("--password", default=None, help="bỏ trống → hỏi (không hiện trên màn hình)")
    usr_sub.add_parser("list")
    usr_pw = usr_sub.add_parser("passwd")
    usr_pw.add_argument("name")
    usr_pw.add_argument("--password", default=None)
    usr_rm = usr_sub.add_parser("rm")
    usr_rm.add_argument("name")
    lg = sub.add_parser("login", help="đăng nhập monas.io.vn lấy token dùng model cloud")
    lg.add_argument("--url", default=None, help="mặc định https://monas.io.vn")
    lg.add_argument("-u", "--user", default=None, help="tên đăng nhập; bỏ trống → hỏi")
    lg.add_argument("--password", default=None, help="bỏ trống → hỏi (không hiện trên màn hình)")
    key = sub.add_parser("key", help=argparse.SUPPRESS)
    key_sub = key.add_subparsers(dest="key_cmd", required=True)
    key_add = key_sub.add_parser("add")
    key_add.add_argument("user")
    key_add.add_argument("--quota", type=int, default=None, help="request/ngày (mặc định theo config)")
    key_sub.add_parser("list")
    key_rm = key_sub.add_parser("rm")
    key_rm.add_argument("user_or_key")
    tun = sub.add_parser("tunnel", help=argparse.SUPPRESS)
    tun.add_argument("--port", type=int, default=None)
    tun.add_argument("--token", default=None, help="named tunnel token (hoặc MONAS_TUNNEL_TOKEN); thiếu = quick tunnel")
    upd = sub.add_parser("update", help="kiểm tra/cập nhật bản mới")
    upd.add_argument("--check", action="store_true", help="chỉ kiểm tra, không cài")

    # --- tài liệu ---
    idx = sub.add_parser("index", help="đánh index tài liệu cho RAG")
    idx.add_argument("path", metavar="<đường_dẫn>", help="file hoặc thư mục (.txt/.md/.pdf)")
    idx.add_argument("--name", help="tên index (mặc định = tên file/thư mục)")
    rg = sub.add_parser("rag", help="hỏi trên tài liệu đã index (trả lời kèm trích dẫn)")
    rg.add_argument("name", metavar="<index>", help="tên index đã tạo bằng `mn index`")
    rg.add_argument("question", metavar="<câu_hỏi>", help="câu hỏi (đặt trong nháy)")
    rg.add_argument("--top-k", type=int, default=6, help="số đoạn đưa vào ngữ cảnh (mặc định 6)")
    rg.add_argument("--model", help="model trả lời (mặc định theo config)")
    summ = sub.add_parser("summary", help="tóm tắt file/tài liệu dài")
    summ.add_argument("path", metavar="<đường_dẫn>", help="file cần tóm tắt")
    summ.add_argument("--focus", help="tập trung vào khía cạnh nào (vd \"quyết định\")")
    summ.add_argument("--model", help="model tóm tắt (mặc định theo config)")

    # --- hỏi đáp ---
    ask = sub.add_parser("ask", help="hỏi nhanh 1 câu (kèm --image để hỏi về ảnh)")
    ask.add_argument("question", metavar="<câu_hỏi>", help="câu hỏi (đặt trong nháy)")
    ask.add_argument("--image", help="file ảnh đính kèm")
    ask.add_argument("--model", help="model trả lời (mặc định theo config)")
    sub.add_parser("chat", help="chat nhiều lượt trong terminal (/help để xem lệnh)")

    # --- media ---
    vid = sub.add_parser("video", help="hỏi về nội dung video (frame + phiên âm)")
    vid.add_argument("path", metavar="<file>", help="file video (cần ffmpeg trên PATH)")
    vid.add_argument("question", metavar="<câu_hỏi>", help="câu hỏi về video")
    stt = sub.add_parser("stt", help="chuyển giọng nói thành chữ")
    stt.add_argument("file", metavar="<file>", help="file audio/video cần phiên âm")
    stt.add_argument("--language", help="mã ngôn ngữ (vd vi, en); bỏ trống = tự nhận")
    tts = sub.add_parser("tts", help="đọc văn bản thành audio")
    tts.add_argument("text", metavar="<văn_bản>", help="văn bản cần đọc (đặt trong nháy)")
    tts.add_argument("-o", "--out", required=True, metavar="<file.wav>", help="file wav đầu ra")
    tts.add_argument("--voice", default="vi", help="vi | en | <tên piper voice> (mặc định vi)")
    usg = sub.add_parser("usage", help=argparse.SUPPRESS)
    usg.add_argument("--days", type=int, default=None)
    usg.add_argument("--user")
    usg.add_argument("--price", action="store_true", help="quy ra USD: giá gốc + giá bán (× cloud_markup)")
    sub.add_parser("voice", help="chat bằng giọng nói (push-to-talk: Enter nói, Enter dừng)")
    _hide_suppressed(p)
    return p


def _hide_suppressed(p: argparse.ArgumentParser) -> None:
    """argparse in literal '==SUPPRESS==' cho subparser ẩn → lọc khỏi danh sách help.

    Chỉ đụng danh sách hiển thị (_choices_actions); `choices` giữ nguyên nên lệnh vẫn chạy.
    """
    for act in p._actions:  # noqa: SLF001 — không có API công khai cho việc này
        if isinstance(act, argparse._SubParsersAction):  # noqa: SLF001
            act._choices_actions = [c for c in act._choices_actions  # noqa: SLF001
                                    if getattr(c, "help", None) != argparse.SUPPRESS]


def _c(code: str) -> str:
    """ANSI chỉ khi stdout là terminal — pipe/file không dính escape code."""
    return f"\x1b[{code}m" if sys.stdout.isatty() else ""


def _stream_print(runtime, model_id: str, msgs: list, cfg=None) -> str:
    """In stream: thinking mờ 'thinking> ...', content thường. Trả về content (không gồm thinking)."""
    out: list[str] = []
    meta: dict = {}
    thinking = False
    for kind, tok in chat.complete(runtime, model_id, msgs, stream=True, meta=meta):
        if kind == chat.THINKING:
            if not thinking:
                print(f"{_c('2')}thinking> ", end="", flush=True)
                thinking = True
            print(tok, end="", flush=True)
            continue
        if kind in (chat.TOOL_CALLS, chat.FINISH):
            if kind == chat.TOOL_CALLS:  # passthrough: CLI không tự chạy tool, in ra để thấy
                print(f"\n{_c('2')}[tool_calls] {tok}{_c('0')}", flush=True)
            continue
        if thinking:
            print(f"{_c('0')}\n", end="", flush=True)
            thinking = False
        print(tok, end="", flush=True)
        out.append(tok)
    if thinking:
        print(_c("0"), end="")
    print()
    if cfg is not None:  # model 9router: ghi token + cost để tính tiền
        usage_mod.record(cfg.usage_file, "local", model_id, meta.get("usage"))
    return "".join(out)


def _size(n: float) -> str:
    return f"{n / 1e9:.2f}GB" if n >= 1e9 else f"{n / 1e6:.0f}MB"


class _PullBar:
    """Progress bar ASCII cho `pull`/`run` (không thêm lib). TTY: vẽ tại chỗ; pipe: mỗi 10%."""

    def __init__(self, width: int = 24, stream=None):
        self.stream = stream or sys.stdout
        self.width = width
        self.tty = self.stream.isatty()
        self.t0 = time.monotonic()
        self.tick = 0.0
        self.marks: dict[str, int] = {}

    def __call__(self, name: str, done: int, total: int) -> None:
        now = time.monotonic()
        final = total > 0 and done >= total
        if not final and now - self.tick < 0.1:
            return
        self.tick = now
        pct = done * 100 // total if total else 0
        if not self.tty:
            step = pct // 10
            if not final and self.marks.get(name) == step:
                return
            self.marks[name] = step
        speed = _size(done / max(now - self.t0, 1e-6))
        filled = self.width * pct // 100
        bar = "[" + "=" * filled + "-" * (self.width - filled) + "]"
        head = f"{name[:36]:<36} {bar} {pct:3d}% {_size(done):>8} {speed}/s" if total else \
               f"{name[:36]:<36} {_size(done):>8} {speed}/s"
        print(("\r" if self.tty else "") + head, end="" if self.tty else "\n",
              flush=True, file=self.stream)
        if final and self.tty:
            print(file=self.stream)


def _ask_password(confirm: bool = False) -> str:
    import getpass

    pw = getpass.getpass("mật khẩu: ")
    if confirm and getpass.getpass("nhập lại: ") != pw:
        raise ValueError("hai lần nhập không khớp")
    return pw


def _pull(spec: str, cfg: Config, file: str | None = None) -> dict | None:
    """Pull + progress bar; lỗi mạng/spec → in message, trả None (CLI return 1)."""
    try:
        return registry.pull(spec, cfg.models_dir, file=file, progress=_PullBar())
    except (ValueError, RuntimeError, httpx.HTTPError, OSError) as e:
        print(f"không tải được {spec!r}: {e}")
        return None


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


_HELP = """lệnh trong chat:
  /clean    xóa màn hình (giữ hội thoại)
  /new      bắt đầu hội thoại mới
  /history  in lại hội thoại hiện tại (↑/↓ = lấy lại câu đã gõ)
  /help     danh sách này
  /exit     thoát (hoặc exit/quit)"""


def _clear_screen() -> None:
    if sys.stdout.isatty():
        print("\x1b[2J\x1b[H\x1b[3J", end="", flush=True)
    else:
        print()


def _print_history(msgs: list) -> None:
    if not msgs:
        print("(hội thoại trống)")
        return
    for i, m in enumerate(msgs, 1):
        who = "bạn" if m["role"] == "user" else "monas"
        text = str(m["content"])
        if len(text) > 2000:
            text = text[:2000] + f"… ({len(text)} ký tự)"
        print(f"{i:>2}. {who}: {text}")


def _chat_loop(runtime, model_id: str, cfg=None) -> int:
    msgs: list = []
    print(f"chat với {model_id} — /help để xem lệnh, /exit để thoát")
    while True:
        try:
            q = _prompt("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        low = q.lower()
        if low in ("exit", "quit", "/exit", "/quit"):
            return 0
        if low == "/help":
            print(_HELP)
            continue
        if low == "/clean":
            _clear_screen()
            continue
        if low == "/new":
            msgs.clear()
            print("(hội thoại mới)")
            continue
        if low == "/history":
            _print_history(msgs)
            continue
        if q.startswith("/"):
            print(f"lệnh {q!r} không rõ — /help")
            continue
        if not q:
            continue
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": _stream_print(runtime, model_id, msgs, cfg)})


def _force_utf8_stdio() -> None:
    """Windows pipe/redirect mặc định cp125x → in tiếng Việt crash UnicodeEncodeError."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        _force_utf8_stdio()  # entry pip gọi main() trực tiếp; argv có giá trị = test → đừng đụng stdio
    try:
        return _run(argv)
    except RuntimeError as e:  # vd thiếu env key của model cloud — báo gọn, không traceback
        print(f"lỗi: {e}", file=sys.stderr)
        return 1
    except httpx.HTTPStatusError as e:  # provider cloud từ chối (401/402/429...)
        try:
            body = e.response.read().decode("utf-8", "replace")[:300]  # stream chưa đọc → phải read()
        except Exception:  # noqa: BLE001
            body = e.response.reason_phrase
        print(f"lỗi {e.response.status_code} từ model cloud: {body}", file=sys.stderr)
        return 1
    except ImportError as e:  # extra [voice]/[tray] chưa cài
        print(f"thiếu thư viện: {e.name or e} — cài: pip install {DIST_NAME}[all]", file=sys.stderr)
        return 1


def _run(argv: list[str] | None = None) -> int:
    load_env()  # key provider cloud nằm ở .env của server, chỉ điền chỗ env còn trống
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
            print(f"Cài bằng pip — nâng cấp:  pip install -U {DIST_NAME}")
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
        entry = _pull(args.spec, cfg, file=args.file)
        if entry is None:
            return 1
        print(f"ok {entry['repo']} → {cfg.models_dir / entry['dest']} ({', '.join(entry['files'])})")
        return 0
    if args.cmd == "create":
        from omni import modelfile as modelfile_mod

        if args.file == "-":
            text = sys.stdin.read()
        else:
            src = Path(args.file)
            if not src.is_file():
                print(f"không thấy {src} — Modelfile tối thiểu:\n  FROM {cfg.default_model}\n  SYSTEM \"Bạn là...\"")
                return 1
            text = src.read_text(encoding="utf-8")
        try:
            e = modelfile_mod.create(args.name, cfg.models_dir, text)
        except (ValueError, RuntimeError) as ex:
            print(ex)
            return 1
        print(f"ok {args.name} ← {e['base']} ({', '.join(f'{k}={v}' for k, v in e['params'].items()) or 'không param'}"
              f"{', có system' if e['system'] else ''})")
        return 0
    if args.cmd in ("cp", "copy"):
        from omni import modelfile as modelfile_mod

        try:
            modelfile_mod.copy(args.src, args.dst, cfg.models_dir)
        except (ValueError, RuntimeError) as ex:
            print(ex)
            return 1
        print(f"ok {args.src} → {args.dst} (chung file gguf, không copy)")
        return 0
    if args.cmd == "user":
        if args.user_cmd == "add":
            try:
                auth.add_user(cfg.accounts_file, args.name, args.password or _ask_password(confirm=True),
                              args.quota or cfg.default_quota_per_day)
            except (ValueError, RuntimeError) as ex:
                print(ex)
                return 1
            print(f"ok user={args.name} quota={args.quota or cfg.default_quota_per_day}/ngày → {cfg.accounts_file}")
            return 0
        if args.user_cmd == "list":
            us = auth.users(cfg.accounts_file)
            if not us:
                print("(trống) — `mn user add <tên>`")
            for name, u in sorted(us.items()):
                print(f"{name:<24} quota={u.get('quota_per_day')}/ngày")
            return 0
        if args.user_cmd == "passwd":
            try:
                auth.set_password(cfg.accounts_file, args.name, args.password or _ask_password(confirm=True))
            except (ValueError, RuntimeError) as ex:
                print(ex)
                return 1
            print(f"ok đổi mật khẩu {args.name} (mọi token cũ đã thu hồi)")
            return 0
        if args.user_cmd == "rm":
            if not auth.remove_user(cfg.accounts_file, args.name):
                print(f"không thấy user {args.name!r}")
                return 1
            print(f"đã xóa user {args.name} + token của họ")
            return 0
    if args.cmd == "login":
        url = (args.url or cloud.cloud_url()).rstrip("/")
        try:
            user = args.user or input("username: ").strip()
            pw = args.password or _ask_password()
            r = httpx.post(f"{url}/auth/login", json={"username": user, "password": pw}, timeout=15)
        except (httpx.HTTPError, ValueError, EOFError) as ex:
            print(f"không đăng nhập được {url}: {ex}")
            return 1
        if r.status_code != 200:
            try:
                msg = r.json()["error"]["message"]
            except (ValueError, KeyError):
                msg = r.text[:200]
            print(f"đăng nhập thất bại ({r.status_code}): {msg}")
            return 1
        tok = r.json()
        cf = cloud.client_file()
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"url": url, "token": tok["access_token"],
                                  "user": tok["user"]["name"]}, indent=2), encoding="utf-8")
        print(f"ok user={tok['user']['name']} — token hết hạn sau {tok['expires_in'] // 86400} ngày")
        print(f"đã lưu token vào {cloud.client_file()} (model cloud trên máy này gọi qua {url})")
        print(tok["access_token"])
        return 0
    if args.cmd == "list":
        rows = registry.list_models(cfg.models_dir)
        if not rows:
            print("(trống) — thử: mn pull whisper-small")
        for r in rows:
            if r.get("base"):  # model dẫn xuất/copy — dùng chung gguf, không có file riêng
                print(f"{r['spec']:<40} {r['kind']:<4} {'':>9}  ← {r['base']}")
            else:
                print(f"{r['spec']:<40} {r['kind']:<4} {r['size'] / 1e9:7.2f}GB  {r['repo']}")
        print(f"\nmodel cloud (trả tiền — đăng nhập tại http://127.0.0.1:{cfg.api_port}/ để dùng):")
        try:
            allm = cloud.models()
            pub = set(cloud.public_models())
            shown = allm if args.all else [m for m in allm if m["id"] in pub]
            for m in shown:
                print(f"{m['id']:<52} cloud  ctx {m.get('context_length', '?')}")
            if not args.all and len(allm) > len(shown):
                print(f"  (+{len(allm) - len(shown)} id nguồn nội bộ ẩn — `mn list --all` để xem)")
        except RuntimeError as e:
            print(f"  ({e})")
        return 0

    runtime = LlamaRuntime(cfg)

    if args.cmd == "usage":
        rows = usage_mod.report(cfg.usage_file, days=args.days, user=args.user)
        if not rows:
            print(f"(trống) — {cfg.usage_file} chưa có request nào")
            return 0
        head = f"{'day':<11}{'user':<12}{'model':<36}{'kind':<6}{'req':>6}{'in':>10}{'cached':>9}{'out':>10}"
        if args.price:
            head += f"{'buy$':>10}{'sell$':>10}"
        print(head)
        buy_total = sell_total = 0.0
        unpriced: set[str] = set()
        local_ids = set(registry.manifest(cfg.models_dir))
        for r in rows:
            line = (f"{r['day']:<11}{str(r['user']):<12}{r['model']:<36}{r['kind']:<6}"
                    f"{r['requests']:>6}{r['prompt']:>10}{r['cached']:>9}{r['completion']:>10}")
            if args.price:
                buy = cloud.cost(r["model"], r["prompt"], r["completion"], r["cached"])
                if buy is None:  # chưa khai giá trong pricing.json
                    buy = r["cost"] or None
                if not buy:
                    line += f"{'-':>10}{'-':>10}"
                    if r["model"] not in local_ids:
                        unpriced.add(r["model"])
                else:
                    sell = buy * cloud.markup(r["model"], cfg.cloud_markup)
                    buy_total += buy
                    sell_total += sell
                    line += f"{buy:>10.4f}{sell:>10.4f}"
            print(line)
        tail = (f"{'TOTAL':<11}{'':<12}{'':<36}{'':<6}{sum(r['requests'] for r in rows):>6}"
                f"{sum(r['prompt'] for r in rows):>10}{sum(r['cached'] for r in rows):>9}"
                f"{sum(r['completion'] for r in rows):>10}")
        if args.price:
            tail += f"{buy_total:>10.4f}{sell_total:>10.4f}"
        print(tail)
        if args.price:
            print(f"markup: mặc định x{cfg.cloud_markup}; model có 'markup' riêng trong pricing.json thì dùng số đó")
            if unpriced - {"local"}:
                print(f"chưa khai giá: {', '.join(sorted(unpriced))} → thêm vào omni/pricing.json")
        return 0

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
        if e.get("base"):
            print(f"base     {e['base']}")
            for k, v in (e.get("params") or {}).items():
                print(f"param    {k} {v}")
            if e.get("system"):
                one = e["system"].replace("\n", " ")
                print(f"system   {one[:100]}{'…' if len(one) > 100 else ''}")
        if e.get("modelfile"):
            print("\n--- Modelfile ---")
            print(e["modelfile"].rstrip())
        return 0
    if args.cmd == "rm":
        if args.model in runtime.status()["models"]:
            runtime.unload(args.model)
        try:
            entry = registry.remove(args.model, cfg.models_dir)
        except RuntimeError as e:
            print(e)
            return 1
        if entry.get("kept"):  # model create/cp khác còn dùng chung file
            print(f"đã xóa {args.model} (giữ file — model khác dùng chung thư mục)")
        else:
            print(f"đã xóa {args.model} ({', '.join(entry.get('files') or [])})")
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

        streamed: dict = {}

        def chat_fn(msgs):  # stream câu trả lời cuối, vẫn trả full text cho rag
            text = _stream_print(runtime, args.model or cfg.default_model, msgs, cfg)
            streamed["answer"] = text
            return text

        res = rag_mod.query(args.question, args.name, cfg.models_dir, runtime, chat_fn, top_k=args.top_k)
        if streamed.get("answer") != res["answer"]:  # chat_fn không được gọi (test/mock) → in thường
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
            print(f"chưa có {args.model!r} — đang tải về")
            if _pull(args.model, cfg) is None:
                return 1
        if args.prompt:
            _stream_print(runtime, args.model, [{"role": "user", "content": args.prompt}], cfg)
        else:
            _chat_loop(runtime, args.model, cfg)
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
        _stream_print(runtime, args.model or cfg.default_model, msgs, cfg)
        return 0
    if args.cmd == "chat":
        return _chat_loop(runtime, cfg.default_model, cfg)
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
