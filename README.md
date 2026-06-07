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
