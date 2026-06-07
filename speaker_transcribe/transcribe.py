"""Speech-to-text via faster-whisper. Returns Segments."""

import sys

from speaker_transcribe.progress import format_progress


def transcribe(wav_path, model_size="small", device="auto", progress=False):
    """Transcribe a wav file. Returns list of {"start", "end", "text"}.

    device: "cpu", "cuda", or "auto" (cuda if available, else cpu).
    progress: if True, print live progress to stderr as audio is processed.
    """
    from faster_whisper import WhisperModel

    resolved_device, compute_type = _resolve_device(device)
    model = WhisperModel(model_size, device=resolved_device, compute_type=compute_type)

    segments_iter, info = model.transcribe(wav_path, language="en")
    total = getattr(info, "duration", None)
    segments = []
    for seg in segments_iter:
        if progress:
            line = format_progress("Transcribing", seg.end, total)
            print(f"\r{line}", end="", file=sys.stderr, flush=True)
        text = seg.text.strip()
        if not text:
            continue
        segments.append({"start": seg.start, "end": seg.end, "text": text})
    if progress:
        print(file=sys.stderr)  # finish the \r line with a newline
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
