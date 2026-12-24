# Local-Only TTS & AI Dubbing (Windows 11 CPU)

VietDub-AI lồng tiếng **100% cục bộ** bằng ONNX Runtime trên CPU (không cần Gemini API Key cho TTS). Gemini chỉ dùng cho ASR/dịch thuật phụ đề.

## 1. Model đang dùng (`i7-1360P / 16 GB RAM`, `threads = 4`)

| Thành phần | Model | Dung lượng | License | Ghi chú |
|---|---|---:|---|---|
| **TTS** | `VieNeu-TTS v3 Turbo (int8)` + `MOSS-Nano-ONNX` | `~682 MB` | Apache-2.0 | RTF `1.003x`, RAM `~1.33 GB`, 25+ giọng + clone WAV/MP3 |
| **Tách nhạc nền** | `UVR-MDX-NET-Inst_HQ_3.onnx` | `63.7 MB` | Apache-2.0 | Giữ nhạc nền/SFX |
| **Phân đoạn thoại** | `pyannote_seg_3_0_int8.onnx` | `1.47 MB` | MIT | `sherpa-onnx` |
| **Embedding chính** | `3dspeaker_campplus_zh_en_16k.onnx` | `26.97 MB` | Apache-2.0 | 192-dim |
| **Kiểm tra chéo** | `wespeaker_zh_cnceleb_resnet34_LM.onnx` | `25.30 MB` | Apache-2.0 | 256-dim, tùy chọn (fallback `CAM++`) |
| **Giới tính giọng** | `voice_gender_ecapa_q8.onnx` | `15.05 MB` | MIT | Q8 uint8, tùy chọn (fallback `F0`) |

- `CAM++` + `WeSpeaker` nạp **đồng thời 1 lần**, tách turn theo ranh giới phụ đề (`≥ 2` câu, `cos ≤ 0.38`) rồi giải phóng ngay.
- `ECAPA-TDNN Q8` phân biệt nam/nữ chịu được tiếng hét & giọng người già (`≥ 60%` nữ, `≤ 40%` nam).

## 2. Cài đặt & Lưu trữ

- Yêu cầu: Python `3.11+`, Node.js `22+`, `FFmpeg`/`FFprobe`.
- TTS chạy trong `backend/.venv_tts` riêng (không PyTorch/CUDA). Cài từ UI (`/dubbing` → **Cài & Tải model**) hoặc `POST /api/dubbing/engines/vieneu/install`.
- Toàn bộ model/cache/dữ liệu nằm trong `storage/` (`tts_models/`, `speaker_models/`, `dubbing/<project_id>/`).

## 3. Đồng bộ & Trộn âm

- **Cache:** khóa SHA-256 theo nội dung, model, voice, style, tốc độ, clone & prosody.
- **Lọc văn bản:** bỏ qua dòng credit (`VI/ZH/EN`) và chú thích `(...)` trong `spoken_text`.
- **Thời lượng & âm lượng:** mượn tối đa `450 ms` khoảng lặng trước khi nén tốc độ (`≤ 1.25x`), chuẩn hóa active-RMS **`-19.5 dBFS`** + động học cảm xúc (`-3.5` → `+2.5 dB`), ducking `-9.0 dB`.
- **Xuất:** MP4 `-c:v copy` hoặc `WAV/M4A/MP3`.

## 4. Profiles CPU

- `Eco` (`2 threads`): nhẹ nhất.
- `Balanced` (`4 threads`, mặc định): cân bằng tốc độ và độ mượt.
- `Performance` (`8 threads`): ưu tiên tốc độ.
