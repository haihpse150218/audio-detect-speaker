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
