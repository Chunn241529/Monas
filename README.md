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

- Python 3.12–3.13 và [uv](https://docs.astral.sh/uv/)
- [`llama-server`](https://github.com/ggml-org/llama.cpp) · bản 2025+ có `--mmproj` (vd `winget install ggml.llamacpp`, hoặc build từ source)
- `ffmpeg` trên PATH (dùng cho video)
- GPU NVIDIA là tùy chọn · có `nvidia-smi` thì tự offload GPU, không thì chạy CPU

## Cài đặt

```bash
uv sync --dev
```

Nếu `llama-server` không nằm trong PATH:

```bash
export OMNI_LLAMA_SERVER=/đường/dẫn/đến/llama-server   # Windows: set OMNI_LLAMA_SERVER=...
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
mn list                                               # model đã pull
mn show gemma-3-4b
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

Mặc định server chỉ nghe `127.0.0.1`. Khi muốn chia sẻ, cần bật API key trước; server từ chối mở ra public khi chưa có key.

```bash
# 1. Tạo key cho từng user
mn key add alice --quota 500     # in ra key sk-... · gửi cho user, không commit
mn key list
mn key rm alice

# 2a. Mở LAN/public trực tiếp
mn serve --host 0.0.0.0 --port 8090

# 2b. Hoặc tunnel qua Cloudflare (không cần mở port router)
mn tunnel --port 8090                     # quick tunnel → URL random *.trycloudflare.com
mn tunnel --token $MONAS_TUNNEL_TOKEN     # named tunnel → URL cố định (tạo ở dashboard)
```

- Không có key nào được tạo = local mode, không auth (phù hợp dùng cá nhân).
- Có key → mọi request `/v1/*` cần header `Authorization: Bearer <key>` hoặc `X-API-Key: <key>` (trừ `/health`).
- Rate limit **60 request/phút/key** + **quota request/ngày per key** · vượt thì trả `429` (rate limit kèm `Retry-After`).
- Quick tunnel đổi URL mỗi lần chạy · dùng để demo/thử; dùng named tunnel + domain cho production.

```bash
curl https://<public-url>/v1/chat/completions \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-3-4b","messages":[{"role":"user","content":"Xin chào"}]}'
```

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
