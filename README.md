# audio-text-detechtect

Local CLI that transcribes English audio and labels each line with an
anonymous speaker (Speaker 1, Speaker 2...). Exports `.txt`, `.json`, `.srt`.

## Setup

1. **Install ffmpeg** and make sure `ffmpeg` runs in your terminal.
   - Windows: `winget install ffmpeg` (or download from https://ffmpeg.org).
2. **Create a HuggingFace token** (free): https://huggingface.co/settings/tokens
3. **Accept model terms** — the diarization pipeline pulls three gated repos.
   Open each and click "Agree and access repository":
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/speaker-diarization-community-1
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
| `--quiet` | suppress progress output (shown by default) | off |

Progress (transcription % and pyannote step bars) prints to **stderr** by
default — handy for long files. Add `--quiet` to silence it. Output files are
written to stdout/disk unaffected, so `--quiet` is safe for scripting.

## Output example (.txt)

```
[Speaker 1] Hello there. How are you?
[Speaker 2] I'm good, thanks.
```

## Models & caching

The ML models are **not** stored in this repo. They download automatically on
the first run into the shared HuggingFace cache and are reused afterwards
(across all projects on the machine):

```
~/.cache/huggingface/hub/        # Linux/macOS
%USERPROFILE%\.cache\huggingface\hub\   # Windows
```

What gets downloaded (~500 MB total):

| Cache folder | Size | Role |
|--------------|------|------|
| `models--Systran--faster-whisper-small` | ~464 MB | Whisper STT (transcription) |
| `models--pyannote--wespeaker-voxceleb-resnet34-LM` | ~25 MB | speaker embedding ("voice fingerprint") |
| `models--pyannote--segmentation-3.0` | ~6 MB | speech segmentation (who speaks when) |
| `models--pyannote--speaker-diarization-community-1` | <1 MB | PLDA used for clustering |
| `models--pyannote--speaker-diarization-3.1` | ~0 MB | pipeline config (points to the above) |

Tips:
- **Inspect:** `ls ~/.cache/huggingface/hub` (PowerShell: `ls $env:USERPROFILE\.cache\huggingface\hub`)
- **Free space:** delete a `models--*` folder; it re-downloads next run.
- **Relocate the cache:** set the `HF_HOME` environment variable to another drive.
- Larger `--model` values download bigger Whisper checkpoints
  (`small` → `Systran/faster-whisper-small`, `large-v3` → ~3 GB).

## How it works

```
audio --[ffmpeg]--> 16k mono wav
         |--[faster-whisper]--> segments  {start, end, text}      (what + when)
         |--[pyannote 3.1]----> turns     {start, end, speaker}   (who + when)
                          \-> assign: label each segment with the speaker it
                              overlaps most in time -> {start, end, speaker, text}
                          \-> format -> .txt / .json / .srt
```

The two models run independently; `assign.py` merges them by time overlap.
Speakers are anonymous (`SPEAKER_00` → "Speaker 1"); no real identities.

## Troubleshooting (Windows)

- **`operator torchvision::nms does not exist`** — torch/torchvision version
  mismatch. Install a matching torchvision from the CPU index, e.g.
  `pip install --index-url https://download.pytorch.org/whl/cpu torchvision==0.25.0`
  (match the torchvision release to your installed torch version).
- **`Could not load libtorchcodec` warning** — harmless here; we read the WAV
  into memory ourselves and hand pyannote a `{waveform, sample_rate}` dict, so
  torchcodec is never used for decoding.
- **`GatedRepoError 403`** — you haven't accepted one of the three gated repos
  (see Setup step 3) with the account that owns your token.

## Development

Run unit tests (no heavy models needed):
```bash
python -m pytest tests/ -v
```
