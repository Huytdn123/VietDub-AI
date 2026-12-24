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
| **VieNeu-TTS v3 Turbo** | `int8` *(mặc định)* | Apache-2.0 | **~682 MB** | `7.96s` | `1331.8 MB` | **`1.003x`** | 25+ | **Có (CPU local)** |
| **VieNeu-TTS v3 Turbo** | `fp32` *(tùy chọn)* | Apache-2.0 | ~1.1 GB | `8.90s` | `1911.5 MB` | `1.176x` | 25+ | **Có (CPU local)** |

*(Mặc định chỉ cần giữ `onnx_int8` + `MOSS-Audio-Tokenizer-Nano-ONNX`; bản `onnx_update` FP32 và `.safetensors` PyTorch không cần thiết khi chạy `int8`.)*

### Speaker Diarization Dual-Model v1.1 (`sherpa-onnx`, CPU, nạp tuần tự)

| Model | Dung lượng | License | Vai trò |
|---|---:|---|---|
| `pyannote_seg_3_0_int8.onnx` | `1.47 MB` | MIT | Phân đoạn lời nói & chồng lấn |
| `3dspeaker_campplus_zh_en_16k.onnx` | `26.97 MB` | Apache-2.0 | Embedding chính (192-dim) |
| `wespeaker_zh_cnceleb_resnet34_LM.onnx` | `25.30 MB` | Apache-2.0 | Embedding kiểm tra chéo (256-dim, tùy chọn — tự fallback về CAM++ nếu thiếu) |

- **Peak RAM thực tế** trên video `10m31s` (`i7-1360P`, CPU-only): **`~397 MB`** (RSS sau khi giải phóng model còn `~80 MB`), thời gian nạp WeSpeaker `~0.15s`.
- **Intra-Turn Change Detector:** quét cửa sổ trượt trên turn `>= 1.6s`, chỉ tách khi cả `CAM++` và `WeSpeaker` đồng thuận độc lập.
- **Conservative Dual-Model Auditor:** chỉ xét anchor `>= 0.9s` không chồng lấn; ưu tiên **tái gán** outlier sang cụm đúng có margin `>= +0.15` trên cả 2 model (kèm kiểm tra ổn định Leave-One-Out) trước khi tạo cụm mới.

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

- **Cache & lọc văn bản:** Khóa cache tính từ SHA-256 của `(nội dung text, provider, model, voice, ngôn ngữ, style, tốc độ, đặc trưng clone, chữ ký prosody)` — **không** phụ thuộc timestamp/vị trí/âm lượng. Dòng credit cuối phim (`VI/ZH/EN`) được đánh dấu `SKIPPED`/`skipped_credit` đồng bộ từ bước dịch đến lồng tiếng; chú thích trong ngoặc `(...)` được lọc khỏi `spoken_text` trước khi đọc (không sửa phụ đề gốc).
- **Đồng bộ thời lượng:** Đo chính xác audio bằng header WAV/FFprobe; tự mượn tối đa **`450 ms`** khoảng lặng phía sau trước khi nén tốc độ bằng FFmpeg `rubberband`/`atempo` (giới hạn `1.25x`, **không nhân dồn** tốc độ đã auto-adjust ở các lần chạy sau và không cắt mất từ cuối). Câu vẫn dài hơn slot sẽ gắn cờ `OVERFLOW`.
- **Cân bằng âm lượng & cảm xúc:** Chuẩn hóa active-RMS nền **`-19.5 dBFS`** đồng đều giữa các giọng, sau đó áp động học cảm xúc có kiểm soát (`whisper -3.5 dB`, `sad -1.5 dB`, `calm -1.0 dB`, `neutral 0 dB`, `cheerful +1.2 dB`, `tense +1.5 dB`, `surprised +1.8 dB`, `angry +2.5 dB`).
- **Trộn & Xuất:** Tách nhạc nền/SFX bằng `UVR-MDX-NET-Inst_HQ_3.onnx` (`63.7 MB`), hòa âm FFmpeg `sidechaincompress` (Dialogue Ducking mặc định **`-9.0 dB`**) và `alimiter`. Xuất **MP4** dùng `-c:v copy` (không encode lại video gốc) hoặc xuất **WAV / M4A / MP3**.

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
- **MOSS-Audio-Tokenizer-Nano-ONNX codec:** Apache License 2.0.
- **UVR-MDX-NET-Inst_HQ_3 (stem separation):** Apache License 2.0 / ONNX Runtime CPU.
- **pyannote-segmentation-3.0 INT8 (`sherpa-onnx`):** MIT License.
- **3D-Speaker CAM++ (`zh_en`) & WeSpeaker CN-Celeb ResNet34-LM:** Apache License 2.0.
