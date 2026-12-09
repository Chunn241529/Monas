# monas

Local multimodal AI stack trên [llama.cpp](https://github.com/ggml-org/llama.cpp) · chat, ảnh, video, giọng nói và RAG, chạy hoàn toàn trên máy của bạn.

API **OpenAI-compatible** · CLI chạy in-process · dữ liệu và model không rời khỏi máy của bạn. Lệnh: `mn`.

## Giới thiệu

monas biến một máy cá nhân thành server AI đa phương thức:

- **Chat & hình ảnh** · model đa phương thức (VLM) chạy qua llama.cpp với mmproj.
- **Hiểu video** · trích frame + phiên âm, ghép thành một prompt cho VLM (chống bịa nội dung).
- **Giọng nói** · STT (faster-whisper), TTS tiếng Việt (Piper), voice push-to-talk.
- **RAG** · tìm kiếm lai BM25 + embedding, trích dẫn có nguồn `[n]`, tóm tắt tài liệu dài.
- **Cloud tùy chọn** · API key per user, rate limit, quota, expose qua cloudflared khi bạn cần.

Mọi model được **tự pull bằng một lệnh** (`mn pull`) từ HuggingFace · không auto-download ngầm.

Phần lõi suy luận chạy trên [llama.cpp](https://github.com/ggml-org/llama.cpp) (đã kèm trong bộ cài); toàn bộ phần còn lại do monas xây dựng.

## Tính năng

| Hạng mục | Chi tiết |
|---|---|
| Model registry | `mn pull alias \| org/repo \| org/repo:QUANT` · resume khi đứt mạng, tự ghép mmproj khớp quant |
| Runtime | Nhiều model chạy song song (chat + embedding), quản lý vòng đời model, `mn ps` / `mn stop` |
| API | `/v1/chat/completions` (stream + ảnh), `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/videos/understand`, `/v1/rag/*` |
| Voice | Push-to-talk (Enter nói, Enter dừng), TTS tiếng Việt |
| RAG | BM25 + Qwen3-Embedding + RRF, trích dẫn `[n]`, summary map-reduce |
| Cloud | API key per user, rate limit + quota, tunnel cloudflared (quick / named) |

## Yêu cầu

- Python 3.12–3.13
- [`llama-server`](https://github.com/ggml-org/llama.cpp) · bản 2025+ có `--mmproj` (vd `winget install ggml.llamacpp`, hoặc build từ source)
- `ffmpeg` trên PATH (dùng cho video)
- GPU NVIDIA là tùy chọn · có `nvidia-smi` thì tự offload GPU, không thì chạy CPU

## Cài đặt

```bash
pip install monas-ai          # lõi: chat, ảnh, RAG, server API
pip install "monas-ai[all]"   # + STT/TTS/voice (faster-whisper, piper) + tray icon
```

Lệnh: `mn` (hoặc `monas`). Kiểm tra: `mn --help`, `mn --version`.

Extra tách riêng nếu muốn gọn:

| Extra | Nội dung |
|---|---|
| `monas-ai[voice]` | `stt`, `tts`, `video`, `voice` (faster-whisper, piper-tts, sounddevice) |
| `monas-ai[tray]` | tray icon của `mn serve` (pystray, pillow) |

`llama-server` không nằm trong PATH thì đặt vào `~/.omni/bin/` (cùng `ffmpeg` nếu muốn) — monas tự tìm ở đó, hoặc set biến môi trường:

```bash
export OMNI_LLAMA_SERVER=/đường/dẫn/đến/llama-server   # Windows: set OMNI_LLAMA_SERVER=...
```

### Từ source (phát triển)

```bash
uv sync --dev
```

## Bắt đầu nhanh

```bash
# 1. Pull model chat (kèm projector cho ảnh/video)
mn pull gemma-3-4b

# 2. Hỏi nhanh
mn ask "1+1 bằng mấy?"
mn ask "Ảnh này có gì?" --image photo.jpg

# 3. Chạy server (mặc định 127.0.0.1:8090)
mn serve

# 4. Gọi API từ terminal khác
curl http://127.0.0.1:8090/v1/models
```

## Model · pull từ HuggingFace

```bash
mn pull whisper-small                                  # alias có sẵn
mn pull bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M   # org/repo:QUANT
mn pull ggml-org/gemma-3-4b-it-GGUF --file tên-file.gguf   # chỉ định thẳng file
mn list                                               # model đã pull + model dẫn xuất
mn show gemma-3-4b
mn create <tên> -f Modelfile                          # tạo từ model đã pull (xem mục Modelfile)
mn cp <nguồn> <đích>                                  # nhân bản model, không tải lại
mn rm gemma-3-4b
```

Alias có sẵn:

| Alias | Dùng cho | Repo |
|---|---|---|
| `gemma-3-4b` | chat + ảnh + frame video | ggml-org/gemma-3-4b-it-GGUF (Q4_K_M) |
| `lfm3-omni` | chat nhanh 2B | LiquidAI/LFM3-Omni-2B-GGUF (F16) |
| `whisper-small` / `whisper-base` | STT | Systran/faster-whisper-* |
| `voice-vi` / `voice-en` | TTS (Piper) | rhasspy/piper-voices |
| `qwen3-embed` | embedding cho RAG | Qwen/Qwen3-Embedding-0.6B-GGUF (Q8_0) |

Quy ước: thiếu model ở đâu thì lệnh đó báo đúng câu `mn pull ...` cần chạy. Quant match theo tên (đúng một match, không đoán); mmproj tự ghép đúng quant.

### Modelfile — model dẫn xuất, không copy file

`mn create` sinh entry mới trỏ chung file gguf của model đã pull (tạo tức thì, 0 byte thêm); `SYSTEM`/`PARAMETER` được áp ở mọi đường chat (CLI, API, voice, RAG), client truyền tham số thì client thắng.

```bash
cat > Modelfile <<'EOF'
FROM gemma-3-4b
PARAMETER temperature 0.3
PARAMETER num_predict 512
PARAMETER stop "<end_of_turn>"
SYSTEM """
Bạn là trợ lý tiếng Việt, trả lời ngắn.
"""
EOF

mn create vi-helper -f Modelfile   # tạo từ model đã pull (hoặc từ model dẫn xuất khác)
mn run vi-helper "chào"
mn cp gemma-3-4b gemma-fast        # nhân bản entry, không tải lại, không copy gguf
mn show vi-helper                  # in lại Modelfile gốc
mn rm vi-helper                    # xóa entry; file gguf còn nếu model khác dùng chung
```

Hỗ trợ: `FROM`, `SYSTEM` (một dòng có nháy hoặc `"""` nhiều dòng), `PARAMETER` (temperature, top_p, top_k, min_p, repeat_penalty, seed, num_predict→n_predict, stop ×n, ...). `mn rm` model gốc bị chặn khi còn model dẫn xuất.

## Lệnh

```bash
mn chat                          # REPL (lịch sử ↑↓, lưu ~/.omni/history)
mn run <model> [prompt]          # không prompt = chat với model đó
mn ask "câu hỏi" [--image f] [--model m]
mn video clip.mp4 "Tóm tắt video"
mn stt clip.wav --language vi
mn tts "Xin chào" -o out.wav --voice vi
mn voice                         # push-to-talk
mn index ./tài_liệu --name docs  # build RAG index (.txt/.md/.pdf)
mn rag docs "Câu hỏi?" --top-k 6
mn summary báo_cáo.pdf --focus "quyết định"
mn ps                            # model đang chạy
mn stop [model]                  # giải phóng RAM/VRAM
```

## API

Server tuân thủ định dạng OpenAI · dùng được với mọi client hỗ trợ `base_url` tùy chỉnh.

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/health` | Trạng thái server |
| GET | `/v1/models` | Danh sách model đã pull |
| POST | `/v1/chat/completions` | Chat (hỗ trợ `stream`, `image_url` dạng data-URI) |
| POST | `/v1/audio/transcriptions` | STT (multipart: `file`, `language`) → `{"text"}` |
| POST | `/v1/audio/speech` | TTS (`input`, `voice`) → `audio/wav` |
| POST | `/v1/videos/understand` | Hiểu video (multipart: `file`, `prompt`) |
| POST | `/v1/rag/index` | Nạp tài liệu vào index (multipart: `file`, `name`) |
| POST | `/v1/rag/query` | Hỏi đáp có trích dẫn (`query`, `name`, `top_k`) |

```bash
# Chat (non-stream)
curl http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-3-4b","messages":[{"role":"user","content":"Xin chào"}]}'

# Chat (stream · SSE)
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-3-4b","stream":true,"messages":[{"role":"user","content":"Kể chuyện"}]}'

# TTS → STT roundtrip
curl http://127.0.0.1:8090/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Xin chào các bạn","voice":"vi"}' -o out.wav
curl http://127.0.0.1:8090/v1/audio/transcriptions -F file=@out.wav
```

Ghi chú model đa phương thức: gửi ảnh qua `image_url` (data-URI) trong messages · đọc ảnh chính là chat kèm ảnh, không có endpoint vision riêng.

## Triển khai công khai (cloud)

Mặc định server chỉ nghe `127.0.0.1`. Mở ra public/tunnel cần có tài khoản trước — server từ chối khởi động khi chưa có.

**Model local luôn mở** — ai chạm được server cũng dùng được model đã pull, không cần tài khoản, không tính hạn mức. **Model cloud (trả tiền) luôn cần đăng nhập**, kể cả khi server ở local mode: phải có token Bearer hợp lệ, và mỗi user có hạn mức cloud riêng theo ngày.

```bash
# 1. Tạo tài khoản (admin, chạy trên máy server)
mn user add alice --quota 500      # hỏi mật khẩu (không hiện); --password cho script
mn user list
mn user passwd alice               # đổi mật khẩu → thu hồi mọi token cũ
mn user rm alice                   # xóa user + token

# 2a. Mở LAN/public trực tiếp
mn serve --host 0.0.0.0 --port 8090

# 2b. Hoặc tunnel qua Cloudflare (không cần mở port router)
mn tunnel --port 8090                     # quick tunnel → URL random *.trycloudflare.com
mn tunnel --token $MONAS_TUNNEL_TOKEN     # named tunnel → URL cố định (tạo ở dashboard)
```

**2. User tự đăng ký / đăng nhập trên web** — web tài khoản là service riêng **Rust (`webd`, axum)**:

```
http://127.0.0.1:8095/          (hoặc https://<tunnel-url>/)
```

`mn serve` tự chạy kèm `webd` nếu thấy binary (`bin/webd.exe` cạnh app, hoặc `webd/target/release/webd.exe` khi dev; build: `cd webd && cargo build --release`). `/` trên daemon Python redirect 307 sang web. Token phát ở Rust và token Python phát dùng chung một `accounts.json` — API hai bên chấp nhận lẫn nhau; mật khẩu scrypt cùng tham số nên `mn user` vẫn quản trị được user tạo từ web.

Trang web có: **kho model** (`/models` — tìm kiếm, lọc theo loại, sắp xếp, copy lệnh `mn pull`; catalog 1000 repo GGUF nhúng trong binary) · đăng nhập · đăng ký (mã mời tùy chọn) · tạo/thu hồi token (nhãn + id) · hạn mức/ngày · bảng dùng cloud 7 ngày kèm giá bán. Token chỉ hiện **một lần** lúc tạo. Env: `MONAS_WEB_ADDR` (mặc định 127.0.0.1:8095), `MONAS_WEB_URL` (URL daemon Python redirect tới), `MONAS_API_URL` (hiện trên web), `MONAS_REGISTER_CODE`, `MONAS_REGISTER_QUOTA`, `MONAS_REGISTER_LOCAL_QUOTA`.

Đăng ký tự do mặc định; muốn đóng cổng thì set env `MONAS_REGISTER_CODE=<mã>` — web sẽ đòi mã mời. User tự đăng ký nhận `register_quota_per_day` (mặc định 100 request/ngày), admin nâng bằng `mn user passwd`/sửa accounts.

**Hai làn tách biệt — local (GPU của máy end-user) và cloud (token/tiền, backend chủ):**

| Env | Mặc định | Ý nghĩa |
|---|---|---|
| `MONAS_LOCAL_SERVE` | `1` | `1` bản cài end-user: chạy model local trên máy — mở, **miễn phí, không token, không quota**. `0` backend chủ: chỉ cloud + billing + thông tin, không đụng GPU |
| `MONAS_LOCAL_CONCURRENCY` | `1` | số suy luận local chạy đồng thời; vượt → chờ tối đa `MONAS_LOCAL_WAIT` giây (120) rồi 503 |

**Hai kiểu máy (tự nhận theo env, không cần cấu hình):**

- **Máy chủ** (`NINEROUTER_KEY` có trong .env): làn cloud gọi thẳng gateway nội bộ, chuỗi fallback + quota + giá bán do server quyết; tunnel `monas.io.vn` phục vụ web + `/v1`.
- **Máy end user** (không có key): model local chạy tại chỗ (mở, miễn phí); model cloud được **relay** lên `MONAS_CLOUD_URL` (mặc định `https://monas.io.vn`) kèm token user lấy từ `mn login` → không cần key, không biết gateway nội bộ; quota/giá do server chủ tính. Token lưu ở `~/.omni/client.json`.

**Tự cập nhật:** thread nền kiểm tra release mới mỗi `MONAS_UPDATE_HOURS` giờ (mặc định 6, tắt bằng `MONAS_UPDATE=0`, đổi repo bằng `MONAS_UPDATE_REPO`). Bản cài (frozen) tự tải asset vào `~/.omni/updates`, ghi trạng thái `~/.omni/update.json`, rồi **áp dụng ở lần khởi động kế tiếp** (helper PowerShell chờ process thoát mới cài — không kill app giữa chừng). Thủ công: `mn update` / `mn update --check`. `/health` (chế độ local) trả `update.available/latest/ready`.

Local **không tính token**: không login, không quota, không hoá đơn; STT/TTS/RAG/video chạy cùng máy. Backend chủ (`MONAS_LOCAL_SERVE=0`) không liệt kê model local trong `/v1/models` và trả 404 nếu bị gọi — GPU chỉ nằm trên máy user. Cloud: quota/rate theo user (`cloud:*`), thiếu token → 401 kèm hướng dẫn đăng ký `monas.io.vn` (dùng tốn token theo bảng giá). Id công khai của cloud **thắng** tên trùng: model local không thể chiếm id cloud (`mn create|cp` chặn đặt tên trùng).

**Hoặc đăng nhập bằng CLI:**

```bash
mn login -u alice --url https://<public-url>
# ok user=alice — token hết hạn sau 30 ngày
# mn-xxxxx...

curl https://<public-url>/v1/chat/completions \
  -H "Authorization: Bearer mn-xxxxx" \
  -H "Content-Type: application/json" \
  -d '{"model":"Monas-flash","messages":[{"role":"user","content":"Xin chào"}]}'
```

API trực tiếp:

```bash
POST /auth/login    {"username":"alice","password":"..."} → {"access_token":"mn-...","token_type":"bearer","expires_in":2592000,"user":{...}}
GET  /auth/me       (Bearer) → {"user":"alice","quota_per_day":500}
POST /auth/logout   (Bearer) → thu hồi token đang dùng
```

- Mật khẩu hash **scrypt** + salt; token chỉ lưu **SHA-256**, TTL 30 ngày (`Config.token_ttl_days`), đổi mật khẩu = thu hồi mọi token cũ; sai mật khẩu 5 lần/5 phút → `429`.
- Route tự phục vụ (miễn đăng nhập): `/health`, `/auth/login`, `/auth/register`, `/`, `/login`, `/v1/models`, và **mọi request dùng model local** (chat, embed, stt, tts, video, rag).
- Model cloud thiếu danh tính → `401` + `WWW-Authenticate: Bearer realm="monas"`; **rate limit + quota/ngày chỉ áp cho request cloud**, khoá theo user (mọi token của cùng user dùng chung hạn mức) · vượt → `429` (`Retry-After` cho rate).
- API key tĩnh kiểu cũ vẫn dùng được: `mn key add <user>` (token không hết hạn, tiện cho service-to-service).
- Quick tunnel đổi URL mỗi lần chạy · dùng để demo/thử; dùng named tunnel + domain cho production.

## Bảng giá bán lại (cloud)

`omni/pricing.json` — giá **gốc** (buy, USD/1M token, lấy giá **peak** để không bao giờ lỗ) + `markup` riêng từng model (thiếu thì × `Config.cloud_markup`). Giá bán = gốc × markup, tính lúc báo cáo (`mn usage --price`, `/auth/usage`) nên đổi giá là restate được lịch sử. Model không khai giá hiện `-`, không đoán.

| Model (combo) | Gốc in / out | Bán in / out | Markup |
|---|---|---|---|
| `Monas-flash` (DeepSeek V4.1 Flash) | $0.30 / $1.20 | $0.40 / $1.60 | 1.33 |
| `Monas-pro` (DeepSeek V4 Pro) | $1.32 / $3.96 | $1.98 / $5.94 | 1.50 |
| `MoseFlash` / `Monas-vision` (Gemini 3.8 Flash) | $0.75 / $3.75 | $1.20 / $6.00 | 1.60 |
| `monas-prod/moonshotai/Kimi-K3` | $3.00 / $15.00 | $4.20 / $21.00 | 1.40 |
| `monas-prod/GLM-5.3` | $1.40 / $4.40 | $2.10 / $6.60 | 1.50 |

DeepSeek là mũi nhọn: flash rẻ hơn gpt-5.1 ($1.25/$10) khoảng 3× input và 6× output. Nguồn + ngày kiểm tra nằm trong `_sources` của file giá. Gemini 3.8 Flash tăng gấp đôi từ 2027-01-01 → phải sửa giá gốc trước ngày đó.

### Một id công khai, nhiều nguồn phía sau

User chỉ thấy **4 id**: `Monas-flash`, `Monas-pro`, `MoseFlash`, `Monas-vision` — ở `mn list`, `/v1/models`, web, tài liệu. `pricing.json` → `routes` giữ chuỗi nguồn thật (vd `Monas-flash` → `ds/deepseek-v4.1-flash` → `ds/deepseek-v4-flash` → … → `deepseek-web/…` → `oc/…-free` → `ollama/…-cloud`). Nguồn trước lỗi 401/402/403/404/408/429/5xx (hết token, hết hạn mức, quá tải, model bị gỡ) → tự nhảy nguồn kế; stream fallback trước khi chunk đầu tiên, giữa stream thì không (đã gửi chữ cho client). `mn list --all` mới thấy 86 id nội bộ (gồm mọi biến thể DeepSeek) để admin kiểm tra.

## Cấu hình

Sửa `omni/config.py` (class `Config`):

| Trường | Mặc định | Ý nghĩa |
|---|---|---|
| `api_host` / `api_port` | `127.0.0.1` / `8090` | địa chỉ server |
| `models_dir` | `~/.omni/models` | nơi lưu model đã pull |
| `default_model` | `gemma-3-4b` | model khi request không chỉ định |
| `stt_model` | `whisper-small` | model STT |
| `ngl` | auto | số layer offload GPU (99 nếu có NVIDIA) |
| `ctx_size` | `0` (theo model) | ép context; >`n_ctx_train` thì chạy được nhưng chất lượng giảm |
| `rope_scale` | `0` (off) | YaRN extrapolate |
| `kv_cache` | `""` (f16) | `q4_0`/`q8_0` · bắt buộc khi ép context >256K |
| `tts_voices` | `vi` → `vi_VN-vais1000-medium` | map tên giọng ngắn → voice Piper |
| `keys_file` | `~/.omni/keys.json` | API key (không tồn tại = local mode) |
| `rate_limit_per_min` | `60` | rate limit per key |
| `default_quota_per_day` | `1000` | quota mặc định khi `key add` không chỉ định |

> Về context dài: model chạy được context lớn hơn `n_ctx_train` (kỹ thuật YaRN + KV quant) nhưng chất lượng giảm dần · dùng RAG (`mn index` / `mn rag`) cho dữ liệu lớn thực tế.

## Phát triển

```bash
uv run pytest tests/ -q    # 57 tests · fake ranh giới (httpx MockTransport, TestClient, monkeypatch HF/ffmpeg)
```
