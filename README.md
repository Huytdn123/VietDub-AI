# VietDub AI — Tạo & Dịch Phụ Đề Tiếng Việt Bằng AI

Ứng dụng web chạy cục bộ (**local-first**) trên Windows 11, chuyên dụng tạo, trích xuất, chỉnh sửa và dịch phụ đề tiếng Việt cho video bằng **Google Gemini API** và **RapidOCR**.

> **Nguyên tắc thiết kế:** VietDub AI **chỉ xử lý phụ đề** — không tạo giọng đọc TTS hay lồng tiếng mới.

## Tính năng chính

- **Nhập video đa nguồn:** Tải video trực tiếp (`MP4`, `MKV`, `MOV`, `AVI`, `WEBM`) hoặc tải từ URL qua `yt-dlp`.
- **Tự động phát hiện nguồn phụ đề:**
  - Trích xuất subtitle track nhúng (`SRT`, `ASS`, `VTT`).
  - Quét **OCR offline trên CPU** bằng `RapidOCR` (không tốn token) hoặc `Gemini Vision OCR` tùy chọn cho video hardsub, hỗ trợ chọn vùng ROI & Adaptive Mask che chữ gốc.
  - Tách audio theo khoảng nghỉ & nhận diện lời thoại AI, lưu **Checkpoint / Resume** cho video dài.
- **Dịch thuật tự nhiên theo ngữ cảnh (Natural Contextual Translation):**
  - Dịch trực tiếp 1 lượt theo ngữ cảnh hội thoại, thuật ngữ (`Glossary`) và phong cách đã chọn (*thoát ý nhưng không thoát nghĩa*).
  - Hỗ trợ **Dịch lại (Đổi Model AI)** theo toàn bộ, câu thiếu/cảnh báo hoặc từng câu, có lưu lịch sử `Undo/Redo`.
- **Trình chỉnh sửa & Xuất file:** Video preview realtime, timeline, tách/gộp/tìm thay thế hàng loạt, tùy chỉnh style/vị trí/nền che và xuất **SRT, VTT, ASS** hoặc **MP4/MKV burn-in** (FFmpeg).

## Yêu cầu hệ thống

- **OS:** Windows 11 x64 (RAM khuyến nghị 16GB, không bắt buộc GPU NVIDIA).
- **Runtime:** Python `3.11+`, Node.js `22+`, `FFmpeg` / `FFprobe` (bản có `libass`).
- **AI:** Google Gemini Developer API Key (lưu mã hóa trong Windows Credential Manager / DPAPI).

## Cài đặt & Khởi chạy

1. **Cài FFmpeg:**
   ```powershell
   winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
   ```
2. **Chạy nhanh 1 chạm** (tự tạo `.venv`, cài dependencies và mở web tại `http://127.0.0.1:5173`):
   - Nhấn đúp `start.bat` hoặc chạy:
   ```powershell
   .\start.ps1
   ```
3. Mở trang **Nhà cung cấp AI** trên giao diện web để nhập và lưu Gemini API Key.

## Cấu trúc dự án

```text
VietDub AI/
├── backend/          # FastAPI + SQLAlchemy + SQLite + Worker Pipeline + RapidOCR
├── frontend/         # React + TypeScript + Vite + Tailwind CSS
├── start.bat         # Script khởi chạy nhanh trên Windows
├── start.ps1         # Script PowerShell khởi chạy Backend & Frontend
└── .env.example      # Mẫu biến môi trường
```

## Giấy phép

Phát hành theo giấy phép [LICENSE](LICENSE).
