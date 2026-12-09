# PROGRESS — `monas` local AI stack (cập nhật 2026-11-27)

Trạng thái tổng: **Phase LOCAL + Phase CLOUD hoàn thành** (kế hoạch: `.hermes/plans/2026-11-26_221938-omni-local-ai-stack.md`).
Lệnh CLI đã đổi `omni` → `monas` (package Python vẫn `omni`, data dir vẫn `~/.omni`). Việc kế tiếp: mục 6.

## 1. Đã hoàn thành (có test + smoke thật)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Scaffold, config, registry `monas pull` (alias \| org/repo \| org/repo:QUANT, resume `.part`, skip file đủ, mmproj khớp quant) | ✅ | 57/57 test `uv run pytest tests/ -q` |
| Runtime supervisor llama-server (multi-instance, `ensure(model_id, extra_args)`, probe liveness Windows-safe) | ✅ | `monas ps` thấy 2 model chạy song song |
| API OpenAI-compatible: `/v1/chat/completions` (stream + ảnh), `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/videos/understand`, `/v1/models`, `/health` | ✅ | curl roundtrip TTS→STT = "Xin chào các bạn!" |
| Media: video (ffmpeg frames + ASR → VLM, chống hallucination), STT faster-whisper CPU int8, TTS Piper | ✅ | `omni video` với clip thật → mô tả đúng; TTS→STT roundtrip |
| CLI ollama-parity: `serve pull run rm list ps show stop(unload) ask chat video stt tts voice` + **history ↑↓** (prompt-toolkit, lưu `~/.omni/history`) | ✅ | smoke từng lệnh |
| Voice turn-based push-to-talk (`monas voice`) | ⚠️ code + test xong | **CHƯA test mic thật — user tự chạy `uv run monas voice`** |
| RAG/summary "1M hiệu dụng": chunking overlap, hybrid BM25 + Qwen3-Embedding cosine, **RRF**, grounded citations `[n]`, summary map-reduce, API `/v1/rag/index` + `/v1/rag/query` | ✅ | `omni rag demo` trả lời đúng + cite [1] plan.md |
| Model: `whisper-small`, `voice-vi` (vais1000), `gemma-3-4b` (Q4_K_M), `lfm3-omni` (**F16 3.47GB**), `qwen3-embed` (Q8_0) — đã pull trong `C:\Users\trung\.omni\models\` | ✅ | manifest.json |
| llama.cpp nâng b10216 → **b12806** (winget ggml.llamacpp) — có `--mmproj`, `--embeddings`, `--rerank`, `/v1/realtime` | ✅ | `llama-server --version` |
| llama.cpp b12806 → **b13043** (1.1.1-dev, winget) — kiến trúc **Qwen4** (`qwen4`, `qwen4exp` trong `llama.dll`) | ✅ | `llama-server --version`; smoke spawn+chat medgemma với binary mới |
| `mn pull` tải **song song nhiều Range** (8 luồng mặc định, `MONAS_PULL_WORKERS` ≤32), resume theo dải 32MB (sidecar `.part.done`) + retry từng dải | ✅ | bench 851MB HF: single 45–64 MB/s ≈ parallel 50–64 MB/s (trần là line/CDN, không phải connection); sha256 khớp; test mock 10 dải + resume |
| Web gộp về **1 framework Rust** (`webd`): `/models` kho model sạch (search + chip lọc + sort + copy lệnh `mn pull`, catalog 1000 GGUF nhúng trong binary), trang login bỏ thuật ngữ kỹ thuật (local-first/request/ngày/API…) | ✅ | `cargo build --release`; curl 200 `/` `/models` `/models.json`; DOM check: search "whisper"→5, chip "Giọng nói"→96 đúng loại, sort A–Z, copy "Đã sao chép" |
| **Web chat** `/chat` (ChatGPT-like): sidebar hội thoại (localStorage), picker model search 3 nguồn (local + catalog + cloud), streaming SSE, markdown + code copy, tool bật/tắt (Tìm web `/tools/search`, Hỏi tài liệu `/v1/rag/query`), đính kèm ảnh, regenerate, mobile | ✅ | UI thật: login → `/chat`, gửi "1+1" → stream "Hai" + usage, model search đúng, hội thoại lưu localStorage; `node --check` JS |
| **Bắt buộc đăng nhập toàn web**, auth qua API server tổng `monas.io.vn` (`MONAS_MASTER_URL`, cookie `monas_session`); `MONAS_MASTER_URL=self` = server tổng auth local; `packaging/start-master.bat` start riêng, không vào installer | ✅ | curl: `/chat` 303 khi thiếu cookie, 200 khi có; `/models.json` 401/200; register 200 + Set-Cookie; `/tools/search` trả kết quả thật; 6/6 cargo test + 168 pytest |
| Context ép: config `ctx_size` / `rope_scale` (YaRN) / `kv_cache` (q4_0) — 1M CHẠY ĐƯỢC nhưng chất lượng chỉ đảm bảo 128K (n_ctx_train) | ✅ | smoke ctx 262144 + YaRN ×2, log `n_ctx_seq > n_ctx_train` |

## 2. Bugs đã fix (đừng vấp lại)

- `os.kill(pid, 0)` trên Windows = **TerminateProcess** (probe liveness giết thật model) → ctypes `OpenProcess`/`GetExitCodeProcess`
- PyAV 19 bỏ kwarg `metadata_errors` → pin `av<19`
- faster-whisper auto-GPU chết thiếu `cublas64_12.dll` → `device="cpu"` int8
- Whisper bịa chữ từ nhạc/game → `vad_filter=True, condition_on_previous_text=False`
- mmproj phải khớp quant (`Q4_K_M` → `mmproj-...-Q4_K_M.gguf`), alias HF phải verify tree trước khi hardcode (piper path, mmproj tên `mmproj-model-f16.gguf`)
- numpy `or` trên array; monkeypatch `httpx.Client` phải capture `real_client` trước (recursion); MSYS path không đưa cho native Python
- `_assign_to_job` gọi `ctypes` nhưng import nằm trong `_kill_job` → NameError bị `except: pass` nuốt, **Job Object fail-safe chưa bao giờ gán process** (app thoát không tự giết llama-server) → `import ctypes` module-level, test `IsProcessInJob`
- `ensure()` tái sử dụng instance mà **bỏ qua `extra_args`** → `/v1/embeddings` **501** nếu server spawn kiểu chat (hoặc generate rác nếu ngược lại) → ghi `args` vào state, mismatch raise "chế độ khác — mn stop"

## 3. Cách chạy

```bash
cd D:\project\monas
uv sync --dev
uv run pytest tests/ -q          # 85 passed
uv run monas serve --port 8090    # daemon (tùy chọn; CLI chạy in-process)
uv run monas ps                   # model đang chạy (hiện có thể còn qwen3-embed + lfm3-omni — `monas stop` để dọn)
```

## 4. Cấu hình đáng nhớ (`omni/config.py`)

- `default_model = "gemma-3-4b"` (đổi `"lfm3-omni"` nếu muốn nhanh hơn — 2B F16)
- `ctx_size=0` (theo model, 128K) · muốn ép 1M: `ctx_size=1048576, rope_scale=8, kv_cache="q4_0"` — demo kỹ thuật, chất lượng thọt sau 128K
- `tts_voices` map tên ngắn → piper locale (`vi` → `vi_VN-vais1000-medium`); Piper không có giọng nói tiếng Việt của LFM3 → giữ Piper cho TTS Việt

## 5. Phase CLOUD — hoàn thành (smoke thật 2026-11-27)

1. ✅ **Auth trước khi mở** (`omni/auth.py`): API key middleware (`Authorization: Bearer` / `X-API-Key`), rate limit 60 req/phút/key + quota req/ngày per key (429 + `Retry-After`), key → user lưu `~/.omni/keys.json` (`monas key add/list/rm`). Guard: từ chối `--host` public VÀ `monas tunnel` khi chưa có key. `/health` miễn auth, không lộ pid/base_url khi auth bật.
2. ✅ **Deploy cloudflared** (`omni/tunnel.py`): `monas tunnel --port 8090` = quick tunnel (URL random trycloudflare.com mỗi lần chạy); `--token` / `MONAS_TUNNEL_TOKEN` = named tunnel (URL cố định, cần user tạo token ở dashboard).
3. ✅ **Multi-user đơn giản**: key → user + quota/ngày (counter in-memory, reset khi restart).
4. ✅ Đổi tên lệnh `omni` → `monas` (script `pyproject`, prog, mọi message pull/index; test 57/57 pass).

Smoke evidence: local 401/401/200 (không key / sai key / đúng key) · req 62 → 429 + `retry-after: 60` · qua public URL `https://...trycloudflare.com` 401/401/200 + `/v1/chat/completions` thật trả lời đúng (`lfm3-omni`) · serve từ chối SystemExit khi `--host 0.0.0.0` chưa có key (unit test).

## 6. Bộ cài Windows + Web landing (2026-11-28)

**Bộ cài — hoàn thành, verify thật:**
- `D:\project\monas\release\`: `monas-0.1.0-win-x64-setup.exe` (177MB, Inno per-user `%LOCALAPPDATA%\Programs\monas`, thêm PATH user, **KHÔNG ký** — SmartScreen sẽ cảnh báo), `monas-0.1.0-win-x64.zip` (640MB portable), `monas-0.1.0-win-x64\` (unpacked 641MB)
- Bundle: `monas.exe` (PyInstaller onedir) + `_internal/` + `bin/` (llama-server b12806 + DLL, ffmpeg.exe). App tự tìm `bin/` cạnh binary (`config.bundle_bin`, PATH prepend trong `cli.main`)
- Models KHÔNG kèm trong bộ cài — user `monas pull ...` sau khi cài
- Verify với PATH sạch (`/c/Windows/System32:/c/Windows`): `--help`, `list`, TTS→STT roundtrip thật ("Xin chào các bạn!"), `key add/list/rm`, `ask "1+1=?" --model lfm3-omni` → "1 + 1 = **2**" (llama-server bundled spawn + inference)
- Build lại: `packaging\build.bat` (pyinstaller → copy bin → zip → ISCC). `packaging/monas_entry.py` ép UTF-8 stdio (fix crash cp1252 khi in tiếng Việt ra pipe). Lưu ý: PATH HKCU installer thêm còn sau khi uninstall; `monas tunnel` cần cloudflared cài riêng

**Tray + cập nhật — hoàn thành (2026-11-28)**: `mn serve` hiện tray icon (logo M rasterize từ `assets/*.svg` → `monas.png`/`monas.ico`) với menu **Cập nhật** + **Tắt hoàn toàn**. Tắt hoàn toàn = dừng server + `runtime.unload()` (giết llama-server) + gỡ tray + `os._exit` (smoke: kill → port giải phóng, không sót process). Cập nhật theo GitHub release (`Chunn241529/Monas`): `mn update` hoặc menu → so sánh `APP_VERSION` với tag release → tải `*-setup.exe`/`.zip` → **cài sau khi app thoát** (PowerShell `Wait-Process` helper để không đè file đang chạy). `mn serve --tray` mặc định, `--no-tray` để headless. Icon nhúng trong `mn.exe` + `setup.exe` (đã verify trích từ cả hai). Test 68/68 (+9 updater). Phát hành: bump `APP_VERSION` (config.py) + version `pyproject` + tag GitHub cho khớp.

**Web landing `D:\project\monas\web` — hoàn thành** (gộp trong repo, three.js + scroll reveal, `node server.js` / `start.bat` :5173): hero căn giữa (nền ambient 3D glow + dust, không card) + **thư viện model kiểu HF**: 1000 model GGUF thật từ HF API (`build-data.mjs` đóng băng `data.json`, fetch 2026-11-27), search không dấu + 6 chip lọc + sort + infinite scroll tự nạp 30 dòng/lần + nút sao chép `monas pull org/repo:QUANT`; strip 6 alias "Có sẵn trong monas". Verify: 0 lỗi console, 1000/1000 dòng khớp data.json, search "qwen" 359/1000, infinite scroll 30→60→90 khi cuộn, 0 em dash. Screenshot: `web/shots/`. Cập nhật data: `node build-data.mjs`.

## 6b. CLI UX: progress bar, thinking, streaming, lệnh trong chat (2026-11-28)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `pull` + `run <model>` có progress bar (TTY vẽ đè `\r`, pipe in mỗi 10%, tốc độ MB/s); `run` model chưa pull → tự pull rồi chạy | ✅ | pull thật `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` 397MB; `mn rm` rồi `mn run` tự tải lại + trả lời |
| Fix resume: `.part` trước đây append mà không gửi `Range` → file hỏng; giờ `Range: bytes=N-`, 206 thì append, 200 (server bỏ Range) thì tải lại từ đầu | ✅ | test + smoke thật: cắt 30MB làm `.part` → pull lại, sha256 khớp file gốc |
| Stream có kiểu `chat.Chunk(kind, text)`: `thinking` (reasoning_content) / `content`; CLI in `thinking>` mờ khi tty, thinking không vào history | ✅ | Qwen3-0.6B: khối thinking + đáp án; `test_stream_print_shows_thinking` |
| Response API: SSE tách `delta.reasoning_content`; non-stream trả `message.reasoning_content`; chunk có `id/object/created/model` | ✅ | serve thật :8097 + curl: SSE `reasoning_content`, non-stream `message.reasoning_content` |
| Lệnh trong chat/run: `/clean` `/new` `/history` `/help` `/exit`; lệnh lạ không gửi cho model | ✅ | chạy thật qua pipe: /new reset context, /history in 2 lượt rồi rỗng |
| `mn rag` stream câu trả lời cuối (nguồn in sau) | ✅ | test dispatch; chưa smoke với index thật |

Test: **97/97** (`uv run pytest tests/ -q`).

## 6c. P0: usage/metering, tool calling, embeddings (2026-12-02)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `usage` trong response (non-stream `usage`, stream chỉ khi client xin `stream_options.include_usage` → chunk `choices:[]` + `usage`) | ✅ | server thật :8097: non-stream `{"prompt_tokens":156,"completion_tokens":130,...}`; stream usage chunk `{"total_tokens":403}` |
| Log token mỗi request → `~/.omni/usage.jsonl` (`omni/usage.py`), `mn usage [--days N] [--user U]` | ✅ | 4 request thật ghi đúng: 3 chat (in 323 / out 626) + 1 embed (in 5) |
| `tools`/`tool_choice` passthrough (whitelist `FORWARD`); non-stream trả `message.tool_calls`, `finish_reason:"tool_calls"`; stream trả `delta.tool_calls` từng mảnh | ✅ | `get_weather({"city":"Hà Nội"})` non-stream; stream 9 chunk tool delta + `finish_reason:"tool_calls"` |
| `--jinja` luôn bật khi spawn llama-server — thiếu là llama.cpp không parse tool_calls | ✅ | `omni/runtime.py`; trước khi thêm, tools không có tool_calls |
| `/v1/embeddings` (dùng `qwen3-embed`, spawn với `--embeddings --pooling last`) | ✅ | 2 input → 1024 dims, vector chuẩn hoá (norm=1) |
| Parser chịu chunk `choices:[]` (trước đây `IndexError`) | ✅ | `chat._stream` skip chunk rỗng, ghi `meta["usage"]` |
| CLI: `_stream_print` bỏ qua `tool_calls`/`finish`, in `[tool_calls]` mờ | ✅ | test dispatch; smoke `mn usage` |

Test: **108/108**.

## 6d. Model trả tiền qua 9router (2026-12-05)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `omni/cloud.py`: một upstream 9router (`http://localhost:20128`, override `MONAS_9ROUTER`), key `NINEROUTER_KEY` trong `.env` server | ✅ | `mn ask --model ds/deepseek-flash` trả lời thật qua gateway |
| Routing: model đã pull (llm/embed) → llama-server; mọi model khác → 9router (`runtime.is_local`) | ✅ | test `test_local_model_never_hits_gateway`; smoke local Qwen3 + remote DeepSeek cùng lúc |
| Không spawn llama-server cho model remote | ✅ | `_NoSpawn.ensure` fail nếu bị gọi |
| 9router non-stream trả `content-type: text/event-stream` + đuôi `data: [DONE]` → `chat._json_body` cắt đuôi | ✅ | probe thật: `.json()` ném "Extra data" nếu không cắt; nay parse OK |
| `mn list` in 72 model 9router (id + context) | ✅ | chạy thật, gateway sống; gateway chết → 1 dòng nhắc `MONAS_9ROUTER` |
| Stream có `reasoning_content` + `usage` (chunk cuối) + `delta.tool_calls`; non-stream có `tool_calls`, `finish_reason` | ✅ | smoke :8097: usage `{3129/51}`, `get_weather` tool call, stream 47 chunk có 86 ký tự thinking |
| Metering: mỗi request ghi token + `cached` + `cost` (nếu gateway báo) → `~/.omni/usage.jsonl`; CLI + server (kể cả RAG/video) | ✅ | 5 request remote ghi đúng (14630 in / 3328 cached / 150 out) |
| `pricing.json` (admin tự điền USD/1M in,out) + `mn usage --price` (buy/sell = gốc × `cloud_markup`, mặc định 1.25, override `MONAS_MARKUP`) | ✅ | với bảng giá mẫu: TOTAL buy `0.0033` / sell `0.0042`; chưa khai giá → cột `-` + nhắc tên model |
| Lỗi gateway surface sạch: CLI in status + body thật, server 400 khi thiếu key / 502 khi provider từ chối | ✅ | 401 "Missing API key" của 9router; `test_stream_error_body_survives_context_close` |

| Text tới end user không lộ upstream: header `mn list`, lỗi thiếu key / gateway chết / 502 provider đều chỉ nói "model cloud" — không tên upstream, không host, không tên env | ✅ | chạy thật với `MONAS_9ROUTER` trỏ port chết → "dịch vụ model cloud tạm không phản hồi"; test chặn 4 chuỗi leak (NINEROUTER/9router/localhost/20128) ở 3 đường: `cloud.require`, `cloud.models`, `_provider_error` |

**Vì sao không tự tính giá bằng DB của 9router**: `usageHistory` ghi token phía provider (khác token gateway trả về: 869 vs 1281 cùng 1 request), combo định tuyến đổi model (`ds/deepseek-flash` → `deepseek-ai/DeepSeek-V4.1-Flash-1017`), và DB trộn traffic của mọi app dùng chung gateway → không quy được về từng request. Vì vậy giá là bảng khai báo, không phải số đoán.

Test: **148/148** Python + **3/3** Rust (webd).

## 7. Modelfile — `mn create` / `mn cp` từ model đã pull

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `omni/modelfile.py`: parse `FROM` / `SYSTEM` (1 dòng có nháy hoặc `"""` nhiều dòng) / `PARAMETER` (alias `num_predict`→`n_predict`, `stop` cộng dồn), validate param theo whitelist `chat.FORWARD` | ✅ | `test_parse_*`; param lạ → lỗi kèm danh sách hỗ trợ |
| `mn create NAME -f Modelfile` (hoặc `-f -` = stdin): entry mới trỏ chung `dest` gguf của base — zero-copy, 0 byte thêm | ✅ | chạy thật trên `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`: `qwen-upper` 0.40GB dùng chung file, tạo tức thì |
| `mn cp SRC DST`: nhân bản entry, không tải lại, không copy gguf | ✅ | `mn cp qwen-upper qwen-upper-copy` → `list` hiện `← base` |
| System/param áp ở **một chỗ** (`chat.complete`) → CLI, `/v1/chat/completions`, voice, RAG đều ăn; client truyền cùng key thì client thắng | ✅ | `test_complete_applies_modelfile`; real `mn run qwen-upper "say hello..."` → `HELLO!` (system "ONLY uppercase"); API thật → `HI` |
| `mn show`: in base/param/system + nguyên văn Modelfile | ✅ | chạy thật |
| Guard xóa: `mn rm` base khi còn model dẫn xuất → chặn; xóa entry dẫn xuất → giữ file đến entry cuối | ✅ | `mn rm unsloth/...` bị chặn đúng câu; rm 2 entry dẫn xuất xong file base còn nguyên |
| `mn list` đánh dấu model dẫn xuất (`← base`, không in size trùng) | ✅ | chạy thật |

ponytail: model dẫn xuất spawn llama-server riêng (state.json key theo tên) — chưa share process theo `dest`; chỉ cần khi VRAM chật với nhiều biến thể cùng base.

## 8. Đăng nhập + token cho model cloud (2026-12-06)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `accounts.json`: user (mật khẩu scrypt + salt 16B, n=2^14) + token (chỉ lưu SHA-256, TTL 30 ngày); ghi atomic `.tmp` → `os.replace`, chmod 600 best-effort | ✅ | `test_secrets_not_stored_in_plaintext` — file không chứa mật khẩu/token gốc |
| `POST /auth/login` → `{access_token, token_type, expires_in, user}`; sai mật khẩu trả cùng một câu cho user có/không tồn tại (dummy scrypt giữ thời gian); 5 lần sai/5 phút → 429 | ✅ | live: login sai 401 cùng message, login đúng 200, `Retry-After` thật |
| `GET /auth/me`, `POST /auth/logout` (thu hồi đúng token đang dùng) | ✅ | live: me 200 → logout 200 → me 401 |
| Middleware: có account/key → chặn mọi route (trừ `/health`, `/auth/login`) như cũ; local mode → cho qua nhưng vẫn nhận token để gắn user + tính quota | ✅ | 137 test; live: thêm account khi server đang chạy → request kế tiếp 401 ngay (reload mỗi request) |
| **Model cloud bắt buộc danh tính kể cả local mode** (`_require_cloud` ở chat/embeddings/rag/video) → 401 + `WWW-Authenticate: Bearer realm="monas"` | ✅ | live: `Monas-flash` ẩn danh 401; có token → qua cổng (400 vì máy dev thiếu key gateway) |
| Model local vẫn ẩn danh khi chưa có account; có account thì phải token | ✅ | live: `unsloth/Qwen3-0.6B:Q4_K_M` ẩn danh 200 (trả lời thật), sau khi tạo account → 401 |
| Quota/rate khoá theo **user** (nhiều token chung hạn mức), `mn user passwd` thu hồi mọi token cũ | ✅ | `test_quota_shared_across_tokens`, `test_password_change_and_rm_revoke_tokens` |
| CLI: `mn user add/list/passwd/rm`, `mn login [-u] [--password] [--url]` | ✅ | live: add → list → login in token; rm → accounts rỗng |
| Guard bind public/tunnel: account **hoặc** key legacy | ✅ | `test_serve_refuses_public_bind_without_keys`, `test_tunnel_refuses_without_keys` |

ponytail: quota đếm cả request lỗi 4xx của user (middleware đếm trước khi biết kết quả) — muốn chỉ tính request thành công thì chuyển sang charge sau `call_next`.

## 9. Local luôn mở · Web tài khoản · Bảng giá bán lại (2026-12-06)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| **Local luôn mở**: middleware chỉ xác định danh tính, không chặn route; request model local (chat/embed/rag/video/stt/tts) chạy ẩn danh kể cả khi server đã có tài khoản | ✅ | live: `unsloth/Qwen3-0.6B:Q4_K_M` ẩn danh 200 khi accounts có user; `test_keys_are_identity_for_cloud_not_a_global_gate` |
| **Cloud tính riêng**: `_require_cloud` đòi token + rate/quota theo user, chỉ áp cho model không có trên máy; local không bị đếm | ✅ | `test_rate_limit_cloud_only`, `test_quota_shared_across_tokens` |
| Web riêng tại `/` + `/login`: đăng nhập, đăng ký (mã mời tùy chọn qua `MONAS_REGISTER_CODE`), tạo/thu hồi token (nhãn + id, token chỉ hiện 1 lần), hạn mức, usage 7 ngày kèm giá bán | ✅ | live :8092: `/` 200 (10.7KB), register→token, tokens CRUD (revoke → token cũ 401), `/auth/usage` trả rows; DOM: không tràn ngang (749<764), 5 card, font/không lỗi chữ (dogfood bằng chính `mn ask --image --model lfm3-omni`) |
| Token API: `GET/POST /auth/tokens`, `DELETE /auth/tokens/{id}` — chỉ trả id/nhãn/hạn, không bao giờ trả token gốc | ✅ | `test_tokens_crud` |
| Đăng ký chặn lạm dụng: 5 đăng ký/giờ/IP; mật khẩu ≥8 ký tự; trùng tên → 400; quota user tự đăng ký = `register_quota_per_day` (100/ngày) | ✅ | `test_register_creates_account_and_token`, `test_register_invite_code` |
| `pricing.json`: 22 model (combo + id trực tiếp qua gateway) với giá gốc **peak** + `markup` riêng; bán = gốc × markup, tính lúc báo cáo | ✅ | `test_usage_endpoint_prices_cloud`: 1M in + 1M out `Monas-flash` → buy $1.50, sell $2.00; `mn usage --price` dùng markup theo model |
| **Một id công khai, nhiều nguồn phía sau**: `pricing.json "routes"` = chuỗi fallback; user chỉ thấy 4 id (`Monas-flash/pro/ vision`, `MoseFlash`) ở `/v1/models`, `mn list`, web; `mn list --all` mới thấy 86 id nội bộ | ✅ | live: `/v1/models` = local + 4 id công khai, `mn list` in "+82 id nguồn nội bộ ẩn"; 5 test fallback |
| Fallback tự động khi nguồn lỗi: 401/402/403/404/408/429/5xx → nguồn kế; non-stream + stream (trước chunk đầu); hết nguồn mới ném lỗi; `meta["upstream"]` ghi nguồn thật để debug (không trả cho user) | ✅ | `test_fallback_non_stream_when_source_exhausted` (402→200), `test_fallback_stream_when_source_exhausted` (429→SSE), `test_fallback_all_fail_raises_last_error` |
| Nguồn giá ghi trong `_sources` (deepseek/gemini/kimi/glm, checked 2026-12-06); Gemini 3.8 Flash tăng gấp đôi 2027-01-01 | ✅ | file giá + README bảng giá |

ponytail: quota đếm cả request cloud lỗi 4xx (đếm trước khi biết kết quả); chưa có thanh toán/nạp tiền — thêm Sepay/Stars khi mở bán thật.

## 10. Web tài khoản riêng — Rust/axum `webd` (2026-12-06)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Service riêng `webd/` (axum): login/register/me/logout, token CRUD (nhãn+id), usage 7 ngày có giá bán, `/configz`, `/healthz`; UI 1 file nhúng `include_str!` | ✅ | live :8095: register→token→me→token CRUD (revoke ⇒ token cũ 401), usage OK; 3 test Rust |
| **Tương thích hai chiều với Python**: cùng `accounts.json` (scrypt log_n=14, salt 16B, token `mn-` base64url 32B lưu SHA-256, id 8 hex, label, expires) | ✅ | live: token do Rust phát → Python `/auth/me` 200, cloud gate qua (400 vì thiếu key gateway); mật khẩu Rust hash → Python `/auth/login` 200; ngược lại `mn user`/`mn key` vẫn đọc được |
| `mn serve` tự spawn webd (`MONAS_WEBD` → `bin/webd.exe` → `webd/target/release` → PATH), gắn Job Object để tắt app là tắt web; đã có ai nghe :8095 thì thôi | ✅ | live: kill cả hai → `mn serve :8092` → `/` 307 → :8095, `/healthz` ok, `/configz` báo api_url :8092 |
| Python bỏ UI cũ (`omni/webui.html` xoá), `/` + `/login` redirect 307 sang `MONAS_WEB_URL` — một nguồn UI duy nhất | ✅ | `test_web_is_separate_service` |
| Redesign theo hướng "operate console": 1 accent, không gradient/emoji/hero, bảng số tabular, sáng/tối theo hệ thống, CSP + nosniff + no-referrer, không external asset | ✅ | ảnh login (`webd/shots/webd-login.png`); DOM: 0 tràn ngang, 3 dòng token, console render sau reload |
| Đóng gói: `packaging/build.bat` build `cargo build --release` + copy `webd.exe` vào `bin/` (thiếu cargo chỉ cảnh báo) | ✅ | spec bỏ datas webui; build.bat bước mới |

## 11. Việc kế tiếp (chưa làm)

1. `uv run monas voice` — test mic + loa thật (user tự nói)
2. Realtime voice — **shortcut**: llama-server b12806 có sẵn `/v1/realtime` WebSocket, lfm3-omni hỗ trợ voice realtime + tool calls (khỏi tự build VAD/streaming)
3. Named tunnel + domain cố định khi có token (hiện quick tunnel đổi URL mỗi lần chạy — demo được, chưa để bán)
4. Nâng cấp RAG (chưa cần): rerank (`llama-server --rerank` đã có sẵn trong build), late chunking
5. Trước khi bán: tự security review + tính giá thật (điện VN, khấu hao PC, phí thanh toán Stars ~30% / Sepay ~1.5%)
6. (tùy chọn) pull thử `org/repo:QUANT` với repo lạ bất kỳ để smoke nhánh resolve mở

## 12. Quy ước

- Repo trinh tại `D:\project\monas`, KHÔNG commit (user tự review)
- Skill `local-model-server` (monas-harness) đã cập nhật procedure + pitfalls — đọc lại trước khi làm tiếp
- Test boundary: fake httpx.MockTransport / monkeypatch HF tree / TestClient; mỗi media path có 1 roundtrip thật
