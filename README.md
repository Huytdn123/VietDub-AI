# VietDub AI — Phụ Đề & Lồng Tiếng Tiếng Việt Local

Ứng dụng web **local-first** trên Windows 11: trích xuất/dịch phụ đề (**Google Gemini API** & **RapidOCR**) và **lồng tiếng tiếng Việt 100% Local ONNX CPU** bằng **VieNeu-TTS v3 Turbo** (không cần API Key cho TTS).

> Chi tiết kỹ thuật & tối ưu CPU/RAM xem tại [docs/LOCAL_TTS.md](docs/LOCAL_TTS.md).

## Tính năng chính

- **Nhập video:** Upload (`MP4`, `MKV`, `MOV`, `AVI`, `WEBM`) hoặc tải URL qua `yt-dlp`.
- **Trích xuất phụ đề:** Đọc track nhúng (`SRT/ASS/VTT`), quét **OCR offline (RapidOCR)** kèm chống lặp/giữ trọn thời lượng & Adaptive Mask, hoặc nhận diện lời thoại AI (hỗ trợ tách nhiều người nói).
- **Dịch tự nhiên theo ngữ cảnh:** Dịch 1 lượt theo hội thoại, Glossary, phong cách, tự động hạ model tuần tự khi lỗi/quá tải (`gemini_auto_model_fallback`), hỗ trợ dịch lại & Undo/Redo.
- **Trình chỉnh sửa & Xuất:** Preview realtime, chỉnh vị trí/style (cỡ chữ mặc định `40px`), chọn track phụ đề, nghe thử lồng tiếng đồng bộ và xuất `SRT/VTT/ASS/MP4`.
- **Lồng tiếng Local-Only TTS (`VieNeu-TTS v3 Turbo INT8`):** Giao diện 3 bước thân thiện, mặc định **1 giọng đọc thống nhất suốt video** với **ngữ điệu & cảm xúc khớp âm thanh gốc**, tự tách giọng nói gốc khỏi nhạc nền/SFX bằng **UVR MDX-NET (ONNX CPU)**, clone giọng từ WAV/MP3 và xuất MP4 `-c:v copy` hoặc WAV/M4A/MP3.

## Yêu cầu & Khởi chạy

- **OS / Runtime:** Windows 11 x64 (16 GB RAM khuyến nghị), Python `3.11+`, Node.js `22+`, `FFmpeg`/`FFprobe`.
- Chạy nhanh bằng `start.bat` hoặc `.\start.ps1` (mở web tại `http://127.0.0.1:5173`).

## Cấu trúc dự án

```text
VietDub AI/
├── backend/    # FastAPI, SQLite, OCR, AI Pipeline & Local TTS Worker
├── frontend/   # React, TypeScript, Vite, Tailwind CSS
├── docs/       # Tài liệu Local TTS
├── start.bat   # Khởi chạy nhanh Windows
└── start.ps1   # Khởi chạy Backend & Frontend
```

Phát hành theo giấy phép [LICENSE](LICENSE).
