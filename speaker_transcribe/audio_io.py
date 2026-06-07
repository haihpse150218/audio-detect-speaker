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
