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
| Context ép: config `ctx_size` / `rope_scale` (YaRN) / `kv_cache` (q4_0) — 1M CHẠY ĐƯỢC nhưng chất lượng chỉ đảm bảo 128K (n_ctx_train) | ✅ | smoke ctx 262144 + YaRN ×2, log `n_ctx_seq > n_ctx_train` |

## 2. Bugs đã fix (đừng vấp lại)

- `os.kill(pid, 0)` trên Windows = **TerminateProcess** (probe liveness giết thật model) → ctypes `OpenProcess`/`GetExitCodeProcess`
- PyAV 19 bỏ kwarg `metadata_errors` → pin `av<19`
- faster-whisper auto-GPU chết thiếu `cublas64_12.dll` → `device="cpu"` int8
- Whisper bịa chữ từ nhạc/game → `vad_filter=True, condition_on_previous_text=False`
- mmproj phải khớp quant (`Q4_K_M` → `mmproj-...-Q4_K_M.gguf`), alias HF phải verify tree trước khi hardcode (piper path, mmproj tên `mmproj-model-f16.gguf`)
- numpy `or` trên array; monkeypatch `httpx.Client` phải capture `real_client` trước (recursion); MSYS path không đưa cho native Python

## 3. Cách chạy

```bash
cd D:\project\monas
uv sync --dev
uv run pytest tests/ -q          # 57 passed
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

## 7. Việc kế tiếp (chưa làm)

1. `uv run monas voice` — test mic + loa thật (user tự nói)
2. Realtime voice — **shortcut**: llama-server b12806 có sẵn `/v1/realtime` WebSocket, lfm3-omni hỗ trợ voice realtime + tool calls (khỏi tự build VAD/streaming)
3. Named tunnel + domain cố định khi có token (hiện quick tunnel đổi URL mỗi lần chạy — demo được, chưa để bán)
4. Nâng cấp RAG (chưa cần): rerank (`llama-server --rerank` đã có sẵn trong build), late chunking
5. Trước khi bán: tự security review + tính giá thật (điện VN, khấu hao PC, phí thanh toán Stars ~30% / Sepay ~1.5%)
6. (tùy chọn) pull thử `org/repo:QUANT` với repo lạ bất kỳ để smoke nhánh resolve mở

## 8. Quy ước

- Repo trinh tại `D:\project\monas`, KHÔNG commit (user tự review)
- Skill `local-model-server` (monas-harness) đã cập nhật procedure + pitfalls — đọc lại trước khi làm tiếp
- Test boundary: fake httpx.MockTransport / monkeypatch HF tree / TestClient; mỗi media path có 1 roundtrip thật
