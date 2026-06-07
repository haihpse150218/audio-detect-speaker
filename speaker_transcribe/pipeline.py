"""Orchestrate: convert -> transcribe -> diarize -> assign."""

import os
import sys

from speaker_transcribe.audio_io import to_wav
from speaker_transcribe.transcribe import transcribe
from speaker_transcribe.diarize import diarize
from speaker_transcribe.assign import assign_speakers


def run(audio_path, hf_token, model_size="small", device="auto",
        num_speakers=None, tmp_dir=None, progress=False):
    """Full pipeline. Returns list of Lines: {"start","end","speaker","text"}.

    A temporary 16k wav is written next to the audio (or in tmp_dir) and
    removed afterward. progress: print stage labels and live progress to stderr.
    """
    def log(msg):
        if progress:
            print(msg, file=sys.stderr, flush=True)

    log("Converting audio...")
    wav_path = to_wav(audio_path, outdir=tmp_dir)
    try:
        log("Step 1/2: transcribing (speech-to-text)")
        segments = transcribe(wav_path, model_size=model_size, device=device,
                              progress=progress)
        log("Step 2/2: diarizing (who spoke when)")
        turns = diarize(wav_path, hf_token, num_speakers=num_speakers,
                        device=device, progress=progress)
        lines = assign_speakers(segments, turns)
        log("Done.")
        return lines
    finally:
        if os.path.isfile(wav_path):
            os.remove(wav_path)
