monas 0.1.0 · bộ cài standalone Windows (không cần cài Python, uv, llama.cpp, ffmpeg)

Phần lõi suy luận chạy trên llama.cpp (kèm sẵn trong bộ cài); toàn bộ phần còn lại
(quản lý model, API, media, giọng nói, RAG, API key) do monas xây dựng.

CÁCH DÙNG
  1. Giải nén monas-0.1.0-win-x64.zip (hoặc chạy file -setup.exe) vào bất kỳ đâu.
  2. Mở terminal (cmd/PowerShell) trong thư mục đó, hoặc thêm thư mục vào PATH.
  3. Lấy model (tải về C:\Users\<ban>\.omni\models, KHÔNG kèm trong bộ cài):

       monas pull gemma-3-4b      # LLM chat + vision
       monas pull whisper-small   # nhận dạng giọng nói (STT)
       monas pull voice-vi        # giọng đọc tiếng Việt (TTS)
       monas pull lfm3-omni       # LLM đa phương thức nhẹ
       monas pull qwen3-embed     # embedding cho RAG

HAI CHẾ ĐỘ (tự nhận, không cần cấu hình)
  • Model local: chạy trên máy bạn, mở sẵn cho mọi client (127.0.0.1:8090) — miễn phí,
    không cần đăng nhập, dữ liệu không rời máy.
  • Model cloud (Monas-flash, Monas-pro, Monas-vision...): cần tài khoản server chủ
      1. Tạo tài khoản + token tại https://monas.io.vn
      2. monas login -u <user> --url https://monas.io.vn     (token lưu ở ~/.omni/client.json)
      3. monas ask --model Monas-flash "..."   hoặc client OpenAI với base_url
         http://127.0.0.1:8090/v1 — request cloud được chuyển tiếp lên
         https://monas.io.vn kèm token của bạn; quota/giá do server chủ tính.
    Model local của bạn không liên quan gì tới server chủ và không bị giới hạn quota.

TỰ CẬP NHẬT
  Bản cài tự kiểm tra bản mới mỗi 6 giờ, tải sẵn và áp dụng ở lần khởi động kế tiếp.
  Thủ công: monas update          (kiểm tra + tải + cập nhật)
           monas update --check  (chỉ kiểm tra)

CÁC LỆNH CHÍNH
  monas --help                  danh sách lệnh
  monas list                    model đã pull
  monas ask "câu hỏi"           hỏi LLM (mặc định gemma-3-4b)
  monas chat                    chat nhiều lượt
  monas tts "Xin chào" -o out.wav --voice vi
  monas stt out.wav             chuyển giọng nói thành chữ
  monas serve                   chạy server API (mặc định 127.0.0.1:8090)
  monas key add ten-ban --quota 100   tạo API key (bắt buộc khi bind public)
  monas key list / monas key rm <key>

Model, voice, key nằm trong C:\Users\<ban>\.omni\ · tải về khi cần, không kèm bộ cài.
llama.cpp (llama-server.exe + thư viện kèm theo) và ffmpeg.exe đã nằm trong thư mục bin\ cạnh monas.exe, app tự tìm.
Lưu ý: `monas tunnel` cần cloudflared cài riêng (winget install cloudflare.cloudflared).
Bộ cài chưa ký số (unsigned) · Windows SmartScreen có thể cảnh báo, chọn "More info" > "Run anyway".
