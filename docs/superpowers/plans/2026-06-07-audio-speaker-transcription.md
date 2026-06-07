# Audio Speaker Transcription Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local CLI that transcribes English audio and labels each line with an anonymous speaker ("Speaker 1", "Speaker 2"), exporting `.txt`, `.json`, and `.srt`.

**Architecture:** A pipeline of small, independent modules: convert audio → wav (ffmpeg), transcribe (faster-whisper), diarize (pyannote.audio), assign each transcript segment to the most-overlapping speaker, then format output. A thin `argparse` CLI orchestrates the steps.

**Tech Stack:** Python 3.10+, faster-whisper, pyannote.audio, torch, python-dotenv, pytest. Requires `ffmpeg` installed on the system.

---

## File Structure

```
audio-text-detechtect/
├── speaker_transcribe/
│   ├── __init__.py
│   ├── types.py         # shared dict shapes / constants
│   ├── audio_io.py      # convert audio → wav 16k mono (ffmpeg)
│   ├── transcribe.py    # faster-whisper → segments
│   ├── diarize.py       # pyannote → speaker turns
│   ├── assign.py        # ghép segment ↔ speaker (pure logic)
│   ├── formatters.py    # xuất txt/json/srt (pure logic)
│   └── pipeline.py      # nối các bước, hàm run()
├── main.py              # CLI (argparse)
├── tests/
│   ├── test_assign.py
│   ├── test_formatters.py
│   └── test_audio_io.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

**Notes:**
- `assign.py` và `formatters.py` là pure logic → phủ unit test đầy đủ (không cần model nặng).
- `transcribe.py` / `diarize.py` gọi model nặng → chỉ smoke test thủ công.
- Data shapes là dict thường (dễ serialize ra JSON):
  - `Segment`: `{"start": float, "end": float, "text": str}`
  - `Turn`: `{"start": float, "end": float, "speaker": str}`
  - `Line`: `{"start": float, "end": float, "speaker": str, "text": str}`

---

## Task 0: Project scaffolding

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `speaker_transcribe/__init__.py`
- Create: `speaker_transcribe/types.py`

- [ ] **Step 1: Init git repo**

Run:
```bash
git init
```
Expected: "Initialized empty Git repository".

- [ ] **Step 2: Create `.gitignore`**

```gitignore
__pycache__/
*.pyc
.env
output/
*.wav
.venv/
venv/
.pytest_cache/
```

- [ ] **Step 3: Create `requirements.txt`**

```
faster-whisper
pyannote.audio
torch
python-dotenv
pytest
```

- [ ] **Step 4: Create `.env.example`**

```
# Get a free token at https://huggingface.co/settings/tokens
# Then accept terms at https://huggingface.co/pyannote/speaker-diarization-3.1
HF_TOKEN=your_huggingface_token_here
```

- [ ] **Step 5: Create `speaker_transcribe/__init__.py`**

```python
"""Local audio transcription with speaker diarization."""
```

- [ ] **Step 6: Create `speaker_transcribe/types.py`**

```python
"""Shared data shapes and constants.

Segment: {"start": float, "end": float, "text": str}
Turn:    {"start": float, "end": float, "speaker": str}
Line:    {"start": float, "end": float, "speaker": str, "text": str}
"""

UNKNOWN_SPEAKER = "UNKNOWN"
```

- [ ] **Step 7: Commit**

```bash
git add .gitignore requirements.txt .env.example speaker_transcribe/__init__.py speaker_transcribe/types.py
git commit -m "chore: project scaffolding"
```

---

## Task 1: assign module (segment ↔ speaker)

This is the core custom logic. Pure functions, fully unit-tested.

**Files:**
- Create: `speaker_transcribe/assign.py`
- Test: `tests/test_assign.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_assign.py`:
```python
from speaker_transcribe.assign import overlap, assign_speakers


def test_overlap_full():
    assert overlap(0.0, 2.0, 0.0, 2.0) == 2.0


def test_overlap_partial():
    assert overlap(0.0, 2.0, 1.0, 3.0) == 1.0


def test_overlap_none():
    assert overlap(0.0, 1.0, 2.0, 3.0) == 0.0


def test_overlap_touching_is_zero():
    assert overlap(0.0, 1.0, 1.0, 2.0) == 0.0


def test_assign_single_speaker():
    segments = [{"start": 0.0, "end": 2.0, "text": "hello"}]
    turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert lines == [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "hello"}
    ]


def test_assign_picks_max_overlap():
    # segment 0-3 overlaps SPEAKER_00 for 1s, SPEAKER_01 for 2s -> SPEAKER_01
    segments = [{"start": 0.0, "end": 3.0, "text": "hi there"}]
    turns = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 3.0, "speaker": "SPEAKER_01"},
    ]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "SPEAKER_01"


def test_assign_sums_multiple_turns_per_speaker():
    # SPEAKER_00 appears twice (0.4+0.4=0.8 total) vs SPEAKER_01 once (0.5)
    segments = [{"start": 0.0, "end": 2.0, "text": "x"}]
    turns = [
        {"start": 0.0, "end": 0.4, "speaker": "SPEAKER_00"},
        {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_01"},
        {"start": 1.0, "end": 1.4, "speaker": "SPEAKER_00"},
    ]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "SPEAKER_00"


def test_assign_no_overlap_is_unknown():
    segments = [{"start": 5.0, "end": 6.0, "text": "lonely"}]
    turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "UNKNOWN"


def test_assign_empty_turns_all_unknown():
    segments = [{"start": 0.0, "end": 1.0, "text": "a"}]
    lines = assign_speakers(segments, [])
    assert lines[0]["speaker"] == "UNKNOWN"


def test_assign_preserves_order_and_text():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "first"},
        {"start": 1.0, "end": 2.0, "text": "second"},
    ]
    turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert [l["text"] for l in lines] == ["first", "second"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_assign.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'speaker_transcribe.assign'`

- [ ] **Step 3: Write minimal implementation**

`speaker_transcribe/assign.py`:
```python
"""Assign each transcript segment to the most-overlapping speaker."""

from collections import defaultdict

from speaker_transcribe.types import UNKNOWN_SPEAKER


def overlap(a_start, a_end, b_start, b_end):
    """Seconds of overlap between [a_start, a_end] and [b_start, b_end]."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(segments, turns):
    """Return Lines: each segment labeled with its max-overlap speaker.

    segments: list of {"start", "end", "text"}
    turns:    list of {"start", "end", "speaker"}
    returns:  list of {"start", "end", "speaker", "text"}
    """
    lines = []
    for seg in segments:
        totals = defaultdict(float)
        for turn in turns:
            ov = overlap(seg["start"], seg["end"], turn["start"], turn["end"])
            if ov > 0:
                totals[turn["speaker"]] += ov

        if totals:
            speaker = max(totals, key=totals.get)
        else:
            speaker = UNKNOWN_SPEAKER

        lines.append({
            "start": seg["start"],
            "end": seg["end"],
            "speaker": speaker,
            "text": seg["text"],
        })
    return lines
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_assign.py -v`
Expected: PASS (all 10 tests)

- [ ] **Step 5: Commit**

```bash
git add speaker_transcribe/assign.py tests/test_assign.py
git commit -m "feat: add segment-to-speaker assignment logic"
```

---

## Task 2: formatters module (txt/json/srt)

Pure logic. Also includes a helper that maps raw speaker labels
(`SPEAKER_00`) to friendly names (`Speaker 1`) in order of first appearance.

**Files:**
- Create: `speaker_transcribe/formatters.py`
- Test: `tests/test_formatters.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_formatters.py`:
```python
import json

from speaker_transcribe.formatters import (
    friendly_names,
    to_txt,
    to_json,
    to_srt,
    _srt_timestamp,
)

LINES = [
    {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text": "Hello there."},
    {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_00", "text": "How are you?"},
    {"start": 3.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "I'm good."},
]


def test_friendly_names_orders_by_first_appearance():
    mapping = friendly_names(LINES)
    assert mapping == {"SPEAKER_00": "Speaker 1", "SPEAKER_01": "Speaker 2"}


def test_friendly_names_keeps_unknown():
    lines = [{"start": 0, "end": 1, "speaker": "UNKNOWN", "text": "x"}]
    assert friendly_names(lines) == {"UNKNOWN": "Unknown"}


def test_to_txt_merges_consecutive_same_speaker():
    out = to_txt(LINES)
    assert out == (
        "[Speaker 1] Hello there. How are you?\n"
        "[Speaker 2] I'm good."
    )


def test_to_json_has_friendly_and_raw_speaker():
    out = to_json(LINES)
    data = json.loads(out)
    assert data[0]["speaker"] == "Speaker 1"
    assert data[0]["speaker_id"] == "SPEAKER_00"
    assert data[0]["start"] == 0.0
    assert data[0]["text"] == "Hello there."


def test_srt_timestamp_format():
    assert _srt_timestamp(0.0) == "00:00:00,000"
    assert _srt_timestamp(3.5) == "00:00:03,500"
    assert _srt_timestamp(3661.250) == "01:01:01,250"


def test_to_srt_structure():
    out = to_srt(LINES)
    blocks = out.strip().split("\n\n")
    assert len(blocks) == 3
    first = blocks[0].split("\n")
    assert first[0] == "1"
    assert first[1] == "00:00:00,000 --> 00:00:01,500"
    assert first[2] == "[Speaker 1] Hello there."


def test_empty_input():
    assert to_txt([]) == ""
    assert json.loads(to_json([])) == []
    assert to_srt([]) == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_formatters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'speaker_transcribe.formatters'`

- [ ] **Step 3: Write minimal implementation**

`speaker_transcribe/formatters.py`:
```python
"""Format labeled lines into txt / json / srt."""

import json

from speaker_transcribe.types import UNKNOWN_SPEAKER


def friendly_names(lines):
    """Map raw speaker ids to 'Speaker N' by order of first appearance.

    UNKNOWN_SPEAKER always maps to 'Unknown'.
    """
    mapping = {}
    counter = 0
    for line in lines:
        spk = line["speaker"]
        if spk in mapping:
            continue
        if spk == UNKNOWN_SPEAKER:
            mapping[spk] = "Unknown"
        else:
            counter += 1
            mapping[spk] = f"Speaker {counter}"
    return mapping


def to_txt(lines):
    """Group consecutive lines from the same speaker into one paragraph."""
    if not lines:
        return ""
    names = friendly_names(lines)
    out = []
    cur_spk = None
    cur_texts = []
    for line in lines:
        spk = line["speaker"]
        if spk != cur_spk:
            if cur_spk is not None:
                out.append(f"[{names[cur_spk]}] {' '.join(cur_texts)}")
            cur_spk = spk
            cur_texts = [line["text"].strip()]
        else:
            cur_texts.append(line["text"].strip())
    out.append(f"[{names[cur_spk]}] {' '.join(cur_texts)}")
    return "\n".join(out)


def to_json(lines):
    """Full detail with both friendly name and raw speaker id."""
    names = friendly_names(lines)
    data = [
        {
            "start": line["start"],
            "end": line["end"],
            "speaker": names[line["speaker"]],
            "speaker_id": line["speaker"],
            "text": line["text"].strip(),
        }
        for line in lines
    ]
    return json.dumps(data, indent=2, ensure_ascii=False)


def _srt_timestamp(seconds):
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3600 * 1000)
    minutes, millis = divmod(millis, 60 * 1000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def to_srt(lines):
    """Standard SRT subtitle blocks with speaker prefix."""
    if not lines:
        return ""
    names = friendly_names(lines)
    blocks = []
    for i, line in enumerate(lines, start=1):
        start = _srt_timestamp(line["start"])
        end = _srt_timestamp(line["end"])
        text = f"[{names[line['speaker']]}] {line['text'].strip()}"
        blocks.append(f"{i}\n{start} --> {end}\n{text}")
    return "\n\n".join(blocks) + "\n"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_formatters.py -v`
Expected: PASS (all 7 tests)

> Note: `to_srt` appends a trailing newline; `test_to_srt_structure` uses
> `out.strip()` before splitting so the trailing newline does not affect it.

- [ ] **Step 5: Commit**

```bash
git add speaker_transcribe/formatters.py tests/test_formatters.py
git commit -m "feat: add txt/json/srt formatters"
```

---

## Task 3: audio_io module (ffmpeg → wav 16k mono)

**Files:**
- Create: `speaker_transcribe/audio_io.py`
- Test: `tests/test_audio_io.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_audio_io.py`:
```python
import shutil
import subprocess
import wave

import pytest

from speaker_transcribe.audio_io import to_wav, FfmpegNotFoundError

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        to_wav(str(tmp_path / "nope.mp3"))


@needs_ffmpeg
def test_converts_to_16k_mono(tmp_path):
    # Generate a 1-second sine tone source with ffmpeg, then convert it.
    src = tmp_path / "src.wav"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-ar", "44100", "-ac", "2", str(src)],
        check=True, capture_output=True,
    )
    out = to_wav(str(src), outdir=str(tmp_path))
    with wave.open(out, "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_audio_io.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'speaker_transcribe.audio_io'`

- [ ] **Step 3: Write minimal implementation**

`speaker_transcribe/audio_io.py`:
```python
"""Convert any audio file to 16kHz mono WAV using ffmpeg."""

import os
import shutil
import subprocess


class FfmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg binary is not on PATH."""


def _ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise FfmpegNotFoundError(
            "ffmpeg not found on PATH. Install it from https://ffmpeg.org/download.html "
            "and make sure 'ffmpeg' is runnable from your terminal."
        )


def to_wav(path, outdir=None):
    """Convert `path` to a 16kHz mono WAV. Returns the output wav path.

    Raises FileNotFoundError if the input does not exist,
    FfmpegNotFoundError if ffmpeg is missing.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    _ensure_ffmpeg()

    base = os.path.splitext(os.path.basename(path))[0]
    target_dir = outdir if outdir else os.path.dirname(os.path.abspath(path))
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, f"{base}.16k.wav")

    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", out_path],
        check=True, capture_output=True,
    )
    return out_path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_audio_io.py -v`
Expected: PASS (`test_missing_file_raises` passes; conversion test passes if ffmpeg installed, else SKIPPED)

- [ ] **Step 5: Commit**

```bash
git add speaker_transcribe/audio_io.py tests/test_audio_io.py
git commit -m "feat: add ffmpeg audio conversion"
```

---

## Task 4: transcribe module (faster-whisper)

Heavy model — no unit test, smoke-tested manually in Task 7.

**Files:**
- Create: `speaker_transcribe/transcribe.py`

- [ ] **Step 1: Write implementation**

`speaker_transcribe/transcribe.py`:
```python
"""Speech-to-text via faster-whisper. Returns Segments."""

from faster_whisper import WhisperModel


def transcribe(wav_path, model_size="small", device="auto"):
    """Transcribe a wav file. Returns list of {"start", "end", "text"}.

    device: "cpu", "cuda", or "auto" (cuda if available, else cpu).
    """
    resolved_device, compute_type = _resolve_device(device)
    model = WhisperModel(model_size, device=resolved_device, compute_type=compute_type)

    segments_iter, _info = model.transcribe(wav_path, language="en")
    segments = []
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        segments.append({"start": seg.start, "end": seg.end, "text": text})
    return segments


def _resolve_device(device):
    """Return (device, compute_type). Falls back to cpu if cuda unavailable."""
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda", "float16"
        except Exception:
            pass
        return "cpu", "int8"
    if device == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"
```

- [ ] **Step 2: Verify it imports**

Run: `python -c "from speaker_transcribe.transcribe import transcribe; print('ok')"`
Expected: `ok` (after `pip install -r requirements.txt`)

- [ ] **Step 3: Commit**

```bash
git add speaker_transcribe/transcribe.py
git commit -m "feat: add faster-whisper transcription"
```

---

## Task 5: diarize module (pyannote.audio)

Heavy model + requires HF token — no unit test, smoke-tested manually in Task 7.

**Files:**
- Create: `speaker_transcribe/diarize.py`

- [ ] **Step 1: Write implementation**

`speaker_transcribe/diarize.py`:
```python
"""Speaker diarization via pyannote.audio. Returns Turns."""


class MissingTokenError(RuntimeError):
    """Raised when no HuggingFace token is available."""


def diarize(wav_path, hf_token, num_speakers=None, device="auto"):
    """Diarize a wav file. Returns list of {"start", "end", "speaker"}.

    hf_token: HuggingFace access token (model gated).
    num_speakers: exact number of speakers if known, else None (auto).
    """
    if not hf_token:
        raise MissingTokenError(
            "HF_TOKEN is required for diarization. Create one at "
            "https://huggingface.co/settings/tokens and accept the terms at "
            "https://huggingface.co/pyannote/speaker-diarization-3.1, "
            "then put it in a .env file as HF_TOKEN=..."
        )

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )

    resolved = _resolve_device(device)
    if resolved == "cuda":
        import torch
        pipeline.to(torch.device("cuda"))

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    annotation = pipeline(wav_path, **kwargs)

    turns = []
    for segment, _track, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "start": segment.start,
            "end": segment.end,
            "speaker": speaker,
        })
    turns.sort(key=lambda t: t["start"])
    return turns


def _resolve_device(device):
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return device
```

- [ ] **Step 2: Verify it imports**

Run: `python -c "from speaker_transcribe.diarize import diarize; print('ok')"`
Expected: `ok` (after `pip install -r requirements.txt`)

- [ ] **Step 3: Commit**

```bash
git add speaker_transcribe/diarize.py
git commit -m "feat: add pyannote speaker diarization"
```

---

## Task 6: pipeline module (wire it together)

**Files:**
- Create: `speaker_transcribe/pipeline.py`

- [ ] **Step 1: Write implementation**

`speaker_transcribe/pipeline.py`:
```python
"""Orchestrate: convert -> transcribe -> diarize -> assign."""

import os

from speaker_transcribe.audio_io import to_wav
from speaker_transcribe.transcribe import transcribe
from speaker_transcribe.diarize import diarize
from speaker_transcribe.assign import assign_speakers


def run(audio_path, hf_token, model_size="small", device="auto",
        num_speakers=None, tmp_dir=None):
    """Full pipeline. Returns list of Lines: {"start","end","speaker","text"}.

    A temporary 16k wav is written next to the audio (or in tmp_dir) and
    removed afterward.
    """
    wav_path = to_wav(audio_path, outdir=tmp_dir)
    try:
        segments = transcribe(wav_path, model_size=model_size, device=device)
        turns = diarize(wav_path, hf_token, num_speakers=num_speakers, device=device)
        lines = assign_speakers(segments, turns)
        return lines
    finally:
        if os.path.isfile(wav_path):
            os.remove(wav_path)
```

- [ ] **Step 2: Verify it imports**

Run: `python -c "from speaker_transcribe.pipeline import run; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add speaker_transcribe/pipeline.py
git commit -m "feat: add pipeline orchestration"
```

---

## Task 7: CLI (main.py)

**Files:**
- Create: `main.py`

- [ ] **Step 1: Write implementation**

`main.py`:
```python
"""CLI: transcribe audio with speaker labels."""

import argparse
import os
import sys

from dotenv import load_dotenv

from speaker_transcribe.audio_io import FfmpegNotFoundError
from speaker_transcribe.diarize import MissingTokenError
from speaker_transcribe.formatters import to_txt, to_json, to_srt
from speaker_transcribe.pipeline import run

FORMATTERS = {"txt": to_txt, "json": to_json, "srt": to_srt}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Transcribe English audio with anonymous speaker labels."
    )
    p.add_argument("audio", help="Path to the audio file (mp3/wav/m4a/...).")
    p.add_argument("--model", default="small",
                   choices=["tiny", "base", "small", "medium", "large-v3"],
                   help="Whisper model size (default: small).")
    p.add_argument("--formats", default="txt,json,srt",
                   help="Comma-separated: txt,json,srt (default: all).")
    p.add_argument("--outdir", default="./output",
                   help="Output directory (default: ./output).")
    p.add_argument("--speakers", type=int, default=None,
                   help="Exact number of speakers if known.")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda"],
                   help="Compute device (default: auto).")
    return p.parse_args(argv)


def main(argv=None):
    load_dotenv()
    args = parse_args(argv)

    hf_token = os.getenv("HF_TOKEN")

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    for f in formats:
        if f not in FORMATTERS:
            print(f"Unknown format: {f}. Valid: txt, json, srt.", file=sys.stderr)
            return 2

    try:
        lines = run(
            args.audio,
            hf_token=hf_token,
            model_size=args.model,
            device=args.device,
            num_speakers=args.speakers,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except FfmpegNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except MissingTokenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not lines:
        print("Warning: no speech detected; writing empty output.", file=sys.stderr)

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.audio))[0]
    for f in formats:
        content = FORMATTERS[f](lines)
        out_path = os.path.join(args.outdir, f"{base}.{f}")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Verify CLI arg parsing works without running models**

Run: `python main.py --help`
Expected: usage text listing all options, exit 0.

- [ ] **Step 3: Verify bad format is rejected**

Run: `python main.py dummy.mp3 --formats bogus`
Expected: stderr "Unknown format: bogus...", exit code 2 (no model loaded).

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "feat: add CLI entry point"
```

---

## Task 8: README + final smoke test

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

`README.md`:
```markdown
# audio-text-detechtect

Local CLI that transcribes English audio and labels each line with an
anonymous speaker (Speaker 1, Speaker 2...). Exports `.txt`, `.json`, `.srt`.

## Setup

1. **Install ffmpeg** and make sure `ffmpeg` runs in your terminal.
   - Windows: `winget install ffmpeg` (or download from https://ffmpeg.org).
2. **Create a HuggingFace token** (free): https://huggingface.co/settings/tokens
3. **Accept model terms:** open
   https://huggingface.co/pyannote/speaker-diarization-3.1 and click agree.
4. **Configure token:** copy `.env.example` to `.env` and set `HF_TOKEN`.
5. **Install deps:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python main.py meeting.mp3 --model small --speakers 2
```

Outputs `output/meeting.txt`, `output/meeting.json`, `output/meeting.srt`.

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | tiny/base/small/medium/large-v3 | small |
| `--formats` | comma list: txt,json,srt | all |
| `--outdir` | output directory | ./output |
| `--speakers` | exact speaker count if known | auto |
| `--device` | auto/cpu/cuda | auto |

## Output example (.txt)

```
[Speaker 1] Hello there. How are you?
[Speaker 2] I'm good, thanks.
```

## Development

Run unit tests (no heavy models needed):
```bash
python -m pytest tests/ -v
```
```

- [ ] **Step 2: Run full unit test suite**

Run: `python -m pytest tests/ -v`
Expected: all assign + formatters tests PASS; audio_io conversion test PASS or SKIPPED (if no ffmpeg).

- [ ] **Step 3: Manual smoke test (requires deps + ffmpeg + HF token)**

Run: `python main.py <some_short_english_clip>.mp3 --speakers 2`
Expected: three files written under `output/`, `.txt` shows `[Speaker N]` prefixes.

> If this fails on first diarization run, it's almost always a missing/unaccepted
> HF token — the error message will say so.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup and usage"
```

---

## Self-Review Notes

- **Spec coverage:** audio_io (Task 3), transcribe (Task 4), diarize (Task 5),
  assign (Task 1), formatters (Task 2), pipeline (Task 6), CLI (Task 7),
  error handling (Tasks 3/5/7), testing (Tasks 1/2/3), deps + setup (Tasks 0/8).
  All spec sections mapped.
- **Type consistency:** Segment/Turn/Line dict shapes consistent across
  assign, formatters, transcribe, diarize, pipeline. `to_json` adds
  `speaker_id` (raw) alongside friendly `speaker` — documented in its test.
- **Error types:** `FfmpegNotFoundError` (audio_io), `MissingTokenError`
  (diarize) both caught in `main.py`.
```
