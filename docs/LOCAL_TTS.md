# Local-Only TTS & AI Dubbing Guide (Windows 11 x64 CPU)

VietDub-AI đã chuyển toàn bộ quy trình lồng tiếng (TTS / Dubbing) sang chạy **100% cục bộ (Local-Only TTS)** bằng ONNX Runtime trên CPU:
- Không cần Gemini API Key để lồng tiếng.
- Không bị giới hạn quota hay lỗi `429 RESOURCE_EXHAUSTED` từ đám mây.
- Gemini API (nếu bạn cấu hình) vẫn được giữ nguyên hoàn toàn cho nhận diện giọng nói (ASR), dịch thuật phụ đề, kiểm duyệt chất lượng và các tính năng ngoài TTS.

---

## 1. Benchmark thực tế trên máy CPU mục tiêu (i7-1360P / 16 GB RAM)

Đo với `threads = 4`, `concurrency = 1`, Windows 11 x64 CPU-only trên cùng 7 nhóm câu tiếng Việt + EN-VI code-switching:

| Engine | Precision | License | Model Cache | Load Time (warm) | RAM Peak | Mean RTF | Presets | Local WAV Cloning |
|---|---|---|---:|---:|---:|---:|---:|---|
| **VieNeu-TTS v3 Turbo** | `int8` | Apache-2.0 | ~1.3 GB | `7.96s` | `1331.8 MB` | **`1.003x`** | 25+ | **Có (CPU local)** |
| **VieNeu-TTS v3 Turbo** | `fp32` | Apache-2.0 | ~1.3 GB | `8.90s` | `1911.5 MB` | `1.176x` | 25+ | **Có (CPU local)** |

**Lý do chọn mặc định:** **VieNeu-TTS v3 Turbo (`int8`)** cho RTF ~1x real-time, RAM ~1.33 GB, hỗ trợ giọng Bắc/Trung/Nam, đọc song ngữ Anh-Việt và hỗ trợ **clone giọng trực tiếp từ WAV/MP3 ngay trên máy không cần Internet**.

---

## 2. Cài đặt Local TTS trên Windows

1. Cần có **Python 3.11+** (đã test trên **Python 3.13.7**), **Node.js 22+**, và **FFmpeg / FFprobe** trong hệ thống.
2. VietDub-AI tự tách môi trường TTS sang `backend/.venv_tts` (không PyTorch, không CUDA, không Gradio) để tránh xung đột với FastAPI.
3. Trong giao diện web, mở mục **Lồng tiếng Local** (`/dubbing`), nhấn **Cài & Tải model** trên card **Local TTS Manager**, hoặc chạy thủ công bằng API `POST /api/dubbing/engines/vieneu/install`.
4. Thư mục lưu model mặc định là `storage/tts_models/hf_cache` (đổi được trong **Cài đặt → Local TTS**). Quá trình tải hỗ trợ resume qua Hugging Face Hub và không tải lại mỗi lần mở ứng dụng.

---

## 3. Sử dụng Giọng dựng sẵn, Voice Cloning & Speaker Mapping

- **Giọng dựng sẵn (Preset Voices):** Lọc theo giới tính/vùng miền (`Hải Đăng` mặc định), nhấn **Nghe thử** hoặc **Đặt mặc định**, có thể ẩn bớt giọng hoặc thêm mô tả cho AI.
- **Clone giọng (Offline Voice Cloning):** Nhấn **Clone giọng mới (WAV/MP3)** (chỉ hiện khi chọn engine hỗ trợ là `VieNeu-TTS`), chọn clip sạch 3–15 giây, nghe trước và cắt khoảng giây mong muốn, nhấn **Tạo & Lưu giọng Clone**. File tham chiếu lưu an toàn trong phạm vi từng dự án tại `storage/dubbing/<project_id>/voices/`.
- **Ánh xạ nhiều nhân vật (Speaker Mapping):** Bảng **Speaker | Provider | Voice | Preview** giữ cố định 1 giọng cho từng `speaker_id`. Nếu một engine gặp lỗi ở một câu, hệ thống **dừng nhân vật đó và báo lỗi** chứ không tự tráo sang giọng khác; khi bạn đổi giọng nhân vật, hệ thống cảnh báo rõ để tránh lẫn giọng trong cùng video.

---

## 4. Cache, Đồng bộ Audio, Trộn & Xuất MP4

- **Cache:** Khóa cache tính từ SHA-256 của `(nội dung text, provider, model, voice, ngôn ngữ, style, tốc độ, đặc trưng clone)` — **không** phụ thuộc timestamp/vị trí/âm lượng. Kéo lệch thời gian hoặc chỉnh gain không làm mất cache. Xóa cache an toàn trực tiếp trên UI (`DELETE /api/projects/{project_id}/dubbing/cache`).
- **Đồng bộ thời lượng:** Đo chính xác audio bằng FFprobe. Nếu audio dài hơn slot phụ đề, hệ thống dùng FFmpeg `rubberband`/`atempo` giới hạn tối đa **1.25x** (cấu hình được đến 1.5x) và **không cắt mất từ cuối** — câu nào vẫn dài hơn slot sẽ gắn cờ `OVERFLOW`.
- **Trộn & Xuất:** Giữ nhạc nền/SFX bằng FFmpeg `sidechaincompress` (Dialogue Ducking) hoặc track âm thanh gốc riêng nếu video có nhiều track audio, bảo vệ méo tiếng bằng `alimiter`. Xuất **MP4** dùng `-c:v copy` (không encode lại video gốc) hoặc xuất **WAV / M4A / MP3**.

---

## 5. Quản lý tài nguyên CPU / RAM & Giới hạn Cloud Mode

- **Resource Profiles:**
  - `Eco` (2 threads): Ít tải CPU/nhiệt nhất, chạy tuần tự.
  - `Balanced` (4 threads, mặc định): Cân bằng tốc độ và độ mượt UI trên laptop Intel Core i7-1360P / 16 GB RAM.
  - `Performance` (8 threads): Chỉ bật khi cần tốc độ tối đa.
- **Lưu ý tản nhiệt:** Suy luận TTS ONNX liên tục vẫn sử dụng nhiều chu kỳ CPU; ứng dụng ưu tiên chạy tiến trình riêng ở mức ưu tiên thấp (`BELOW_NORMAL_PRIORITY_CLASS`) và mặc định tránh chạy song song với tác vụ burn-in FFmpeg nặng, **không cam kết laptop luôn mát** khi chạy tác vụ dài liên tục.
- **Phạm vi Local Mode vs Cloud Mode:** Hiện tại toàn bộ Local TTS Worker chạy trực tiếp trên `127.0.0.1` cùng máy người dùng. Kiến trúc Cloud/Remote Worker (khi backend chạy trên server cloud như Render và worker chạy ở máy người dùng kết nối outbound an toàn) chưa được kích hoạt trong bản này và không dùng mock worker giả lập.

---

## 6. Giấy phép thành phần (Licenses)

- **VieNeu-TTS (code & weights `pnnbao-ump/VieNeu-TTS-v3-Turbo`):** Apache License 2.0.
- **MOSS-Audio-Tokenizer-Nano codec:** Apache License 2.0.
- **ZeroTTS (code & weights `zeroweight-ai/ZeroTTS`):** MIT License; bộ chuẩn hóa tiếng Việt (`soe-vinorm` lexicon): MIT License.
- **sea-g2p:** Xem metadata package trong `backend/.venv_tts` (tách biệt theo giấy phép thư viện nguồn mở của tác giả `pnnbao97/sea-g2p`).
