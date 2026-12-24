# VietDub AI

Ứng dụng web **local-first** (Windows 11) trích xuất/dịch phụ đề (**Gemini API** & **RapidOCR**) và **lồng tiếng tiếng Việt 100% Local CPU** (**VieNeu-TTS v3 Turbo INT8**, không cần API Key cho TTS).

> Chi tiết model & tối ưu CPU/RAM: [docs/LOCAL_TTS.md](docs/LOCAL_TTS.md).

## Tính năng chính

- **Nhập video:** Upload (`MP4`, `MKV`, `MOV`, `AVI`, `WEBM`) hoặc tải URL qua `yt-dlp`.
- **Phụ đề & Dịch:** Đọc track nhúng, OCR offline (`RapidOCR`), dịch ngữ cảnh có Glossary, tự lọc bỏ dòng credit cuối phim (`VI/ZH/EN`).
- **Trình chỉnh sửa:** Preview realtime, nghe thử bản lồng tiếng (`Âm thanh gốc` / `1 giọng` / `Đa giọng` trong 1 nút), xuất `SRT/VTT/ASS/MP4`.
- **Lồng tiếng Local TTS:**
  - Tách biệt hoàn toàn `1 giọng` và `Nhiều người nói` (dùng chung cache TTS, nút xóa sạch riêng từng chế độ).
  - Phân tách người nói chỉ bằng âm thanh (`pyannote-seg-3.0 INT8` + `CAM++` + `WeSpeaker` nạp đồng thời 1 lần) + phân loại giới tính **`ECAPA-TDNN Q8` (`15 MB`, MIT)**.
  - Đủ 25 giọng VieNeu + Voice Clone (`SPEAKER_00` cố định `Thiện Minh`), tách nhạc nền `UVR MDX-NET`, cân bằng active-RMS `-19.5 dBFS`, xuất MP4 `-c:v copy`.

## Khởi chạy

- Yêu cầu: Windows 11 x64 (`16 GB RAM`), Python `3.11+`, Node.js `22+`, `FFmpeg`/`FFprobe`.
- Chạy `start.bat` hoặc `.\start.ps1` → mở `http://127.0.0.1:5173`.

## Cấu trúc

```text
backend/   # FastAPI, SQLite, OCR, Diarization & Local TTS
frontend/  # React, TypeScript, Vite, Tailwind CSS
docs/      # Tài liệu kỹ thuật (LOCAL_TTS.md)
storage/   # DB, media, model, cache (không đưa lên Git)
```

Giấy phép: [LICENSE](LICENSE).
