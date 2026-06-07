# Audio Speaker Transcription — Design Spec

**Date:** 2026-06-07
**Status:** Approved (design)

## Mục tiêu

Một công cụ CLI chạy local (offline) nhận file audio tiếng Anh và xuất ra
transcript có gán nhãn người nói (speaker diarization vô danh: "Speaker 1",
"Speaker 2"...). Hỗ trợ xuất nhiều định dạng: `.txt`, `.json`, `.srt`.

## Phạm vi (scope)

**Trong phạm vi:**
- Speech-to-text tiếng Anh (faster-whisper).
- Diarization vô danh — không nhận diện danh tính thật, không cần mẫu giọng.
- Chạy local/offline (CPU hoặc GPU CUDA nếu có).
- CLI với tham số tùy chọn.
- Xuất `.txt`, `.json`, `.srt`.

**Ngoài phạm vi (YAGNI):**
- Speaker identification (gán tên thật / enrollment).
- Đa ngôn ngữ / tiếng Việt.
- Web UI.
- Cloud API.
- Real-time streaming.

## Kiến trúc & luồng dữ liệu

```
audio file (mp3/wav/m4a...)
   │
   ▼
[1] audio_io      → ffmpeg convert sang wav 16kHz mono
   │
   ├──────────────┬──────────────────┐
   ▼              ▼
[2] transcribe   [3] diarize         (tuần tự, dùng chung file wav)
faster-whisper   pyannote.audio
   │ segments     │ speaker turns
   │ [{start,end, │ [{start,end,
   │   text}]     │   speaker}]
   ▼              ▼
   └──────┬───────┘
          ▼
[4] assign   → mỗi segment gán cho speaker trùng thời gian nhiều nhất
          │     → [{start, end, speaker, text}]
          ▼
[5] format   → xuất .txt / .json / .srt
          ▼
      output files
```

Mỗi khối là module độc lập, interface rõ ràng, test riêng được. CLI (`main.py`)
chỉ điều phối: đọc tham số → gọi lần lượt 1→5.

## Cấu trúc thư mục

```
audio-text-detechtect/
├── speaker_transcribe/
│   ├── __init__.py
│   ├── audio_io.py      # [1] convert audio → wav 16k mono
│   ├── transcribe.py    # [2] faster-whisper → segments
│   ├── diarize.py       # [3] pyannote → speaker turns
│   ├── assign.py        # [4] ghép segment ↔ speaker
│   ├── formatters.py    # [5] xuất txt/json/srt
│   └── pipeline.py      # nối 1→5, hàm run() chính
├── main.py              # CLI (argparse)
├── tests/               # test từng module
├── requirements.txt
├── .env.example         # chứa HF_TOKEN
└── README.md
```

## Module & interface

| Module | Hàm chính | Input → Output |
|--------|-----------|----------------|
| `audio_io` | `to_wav(path) -> wav_path` | file bất kỳ → wav 16kHz mono (ffmpeg) |
| `transcribe` | `transcribe(wav, model_size, device) -> list[Segment]` | wav → `[{start, end, text}]` |
| `diarize` | `diarize(wav, hf_token, num_speakers=None) -> list[Turn]` | wav → `[{start, end, speaker}]` |
| `assign` | `assign_speakers(segments, turns) -> list[Line]` | gộp → `[{start, end, speaker, text}]` |
| `formatters` | `to_txt / to_json / to_srt(lines)` | → string mỗi định dạng |
| `pipeline` | `run(audio, opts) -> lines` | điều phối toàn bộ |

Kiểu dữ liệu nội bộ (dict đơn giản, dễ serialize):
- `Segment`: `{"start": float, "end": float, "text": str}`
- `Turn`: `{"start": float, "end": float, "speaker": str}`
- `Line`: `{"start": float, "end": float, "speaker": str, "text": str}`

### Logic `assign` (phần tự viết — quan trọng nhất)

Với mỗi `segment`, tính tổng độ trùng thời gian (overlap) với từng `speaker`
qua các `turn` của họ. Overlap giữa `[a1,a2]` và `[b1,b2]` =
`max(0, min(a2,b2) - max(a1,b1))`. Gán segment cho speaker có **tổng overlap
lớn nhất**. Nếu không trùng turn nào → gán `"UNKNOWN"`.

## Định dạng output

- `.txt`: `[Speaker 1] Hello, how are you?` — gộp các dòng liên tiếp cùng speaker.
- `.json`: list `[{start, end, speaker, text}]` đầy đủ timestamp.
- `.srt`: phụ đề chuẩn (số thứ tự + `HH:MM:SS,mmm --> ...` + prefix tên speaker).

Tên file output theo tên file audio gốc, lưu vào `--outdir` (mặc định `./output`).

## CLI

```
python main.py <audio_file> [options]

Options:
  --model       tiny|base|small|medium|large-v3   (mặc định: small)
  --formats     txt,json,srt                       (mặc định: tất cả)
  --outdir      thư mục lưu kết quả                 (mặc định: ./output)
  --speakers    số người nói nếu biết trước         (mặc định: tự suy luận)
  --device      cpu|cuda                            (mặc định: auto-detect)
```

Ví dụ: `python main.py meeting.mp3 --model small --speakers 2`
→ xuất `output/meeting.txt`, `output/meeting.json`, `output/meeting.srt`.

## Xử lý lỗi

- Không tìm thấy file audio → báo lỗi rõ ràng + thoát code != 0.
- Không có `ffmpeg` trong PATH → báo "cần cài ffmpeg" + hướng dẫn.
- Thiếu `HF_TOKEN` hoặc chưa đồng ý điều khoản pyannote → báo rõ phải làm gì.
- Audio rỗng / quá ngắn → cảnh báo, vẫn xuất file trống hợp lệ.
- Không có GPU → tự fallback về CPU (chậm hơn, vẫn chạy).

## Testing

- `assign`: test bằng dữ liệu giả (segments + turns dựng tay) — không cần model thật.
  Đây là logic cốt lõi cần phủ test kỹ (các case: overlap một phần, nhiều turn,
  không overlap → UNKNOWN, biên giáp ranh).
- `formatters`: kiểm tra string txt/json/srt đúng định dạng (đặc biệt timestamp srt).
- `audio_io`: convert 1 file mẫu ngắn → kiểm tra ra wav 16k mono.
- `transcribe` / `diarize`: smoke test riêng (gọi model nặng), không chạy trong
  unit test thường.

## Dependencies

`requirements.txt`:
```
faster-whisper      # STT
pyannote.audio      # diarization
torch               # backend (CPU hoặc CUDA)
python-dotenv       # đọc HF_TOKEN từ .env
```

Yêu cầu hệ thống: **ffmpeg** cài sẵn (không qua pip).

## Setup ban đầu (ghi trong README)

1. Cài ffmpeg.
2. Tạo HuggingFace token miễn phí.
3. Vào trang `pyannote/speaker-diarization-3.1` bấm đồng ý điều khoản.
https://huggingface.co/pyannote/speaker-diarization-3.1
https://huggingface.co/pyannote/segmentation-3.0
https://huggingface.co/pyannote/speaker-diarization-community-1
4. Bỏ token vào file `.env` (`HF_TOKEN=...`).
5. `pip install -r requirements.txt`.
```
