# VietDub AI — Phụ Đề & Lồng Tiếng Tiếng Việt Local

Ứng dụng web **local-first** trên Windows 11: trích xuất/dịch phụ đề (**Google Gemini API** & **RapidOCR**) và **lồng tiếng tiếng Việt 100% Local CPU** bằng **VieNeu-TTS v3 Turbo** (không cần API Key cho TTS).

> Chi tiết kỹ thuật & tối ưu CPU/RAM xem tại [docs/LOCAL_TTS.md](docs/LOCAL_TTS.md).

## Tính năng chính

- **Nhập video:** Upload (`MP4`, `MKV`, `MOV`, `AVI`, `WEBM`) hoặc tải URL qua `yt-dlp`.
- **Phụ đề & Dịch thuật:** Đọc track nhúng (`SRT/ASS/VTT`), quét **OCR offline (RapidOCR)**, dịch theo ngữ cảnh hội thoại có Glossary, tự động bỏ qua dòng credit cuối phim (`VI/ZH/EN`, đồng bộ cả dịch, kiểm tra phụ đề và lồng tiếng), và tự động fallback model Gemini.
- **Trình chỉnh sửa & Xuất:** Preview realtime, chỉnh style/vị trí, đồng bộ dự án đang mở giữa các tab, nghe thử bản lồng tiếng (`1 giọng` / `Đa giọng`) và xuất `SRT/VTT/ASS/MP4`.
- **Lồng tiếng Local TTS (`VieNeu-TTS v3 Turbo INT8`):**
  - **2 chế độ tách biệt hoàn toàn:** `1 giọng` và `Nhiều người nói (Âm thanh)` có file đồng bộ, bản trộn (`mixed_single.m4a` / `mixed_multi.m4a`) và nút **Xóa sạch bản này** riêng biệt (dùng chung cache TTS).
  - **Phân tách người nói Dual-Model v1.1 (chỉ âm thanh, nạp tuần tự):** `sherpa-onnx` (`pyannote-seg-3.0 INT8` + `CAM++ zh_en` + `WeSpeaker CN-Celeb ResNet34-LM`), tự phát hiện đổi người nói nội turn, kiểm toán cụm bảo thủ (ưu tiên tái gán ngoại lai sang cụm đúng trước khi tách mới, tự fallback về `CAM++` nếu thiếu model phụ). Hỗ trợ cả video người thật, hoạt hình và thuyết minh ngoài khung hình.
  - **Tự chọn giọng thông minh (local):** Đủ **25 giọng preset VieNeu + Voice Clone**, đo F0 chống nhảy quãng tám và lọc đoạn hét, không suy luận tuổi từ F0, không thiên lệch vùng miền; `SPEAKER_00` (`Người kể chuyện`) cố định giọng `Thiện Minh`.
  - **Chất lượng âm thanh & cảm xúc:** Tách nhạc nền/SFX bằng **UVR MDX-NET (ONNX CPU)**, lọc chú thích ngoặc trong `spoken_text`, mượn tối đa `450 ms` khoảng lặng trước khi nén tốc độ, cân bằng **active-RMS `-19.5 dBFS`** kèm động học cảm xúc (`-3.5` đến `+2.5 dB`), ducking mặc định `-9.0 dB`, xuất MP4 `-c:v copy` hoặc `WAV/M4A/MP3`.

## Yêu cầu & Khởi chạy

- Windows 11 x64 (16 GB RAM khuyến nghị), Python `3.11+`, Node.js `22+`, `FFmpeg`/`FFprobe`.
- Chạy `start.bat` hoặc `.\start.ps1` (mở web tại `http://127.0.0.1:5173`).

## Cấu trúc dự án

```text
VietDub AI/
├── backend/    # FastAPI, SQLite, OCR, AI Pipeline, Speaker Diarization & Local TTS
├── frontend/   # React, TypeScript, Vite, Tailwind CSS
├── docs/       # Tài liệu kỹ thuật Local TTS
├── storage/    # Dữ liệu runtime (DB, media, model, cache — không đưa lên Git)
├── start.bat   # Khởi chạy nhanh Windows
└── start.ps1   # Khởi chạy Backend & Frontend
```

Phát hành theo giấy phép [LICENSE](LICENSE).
