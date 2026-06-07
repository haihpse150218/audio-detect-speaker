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
