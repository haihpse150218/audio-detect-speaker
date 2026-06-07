"""Speaker diarization via pyannote.audio. Returns Turns."""

import wave


class MissingTokenError(RuntimeError):
    """Raised when no HuggingFace token is available."""


def _load_waveform(wav_path):
    """Load a 16-bit PCM WAV into a pyannote audio dict.

    Reading the audio ourselves and handing pyannote an in-memory
    {"waveform", "sample_rate"} dict avoids its torchcodec backend, which on
    Windows needs the shared-DLL ffmpeg build we don't ship. Our pipeline
    always feeds a 16kHz mono PCM wav (produced by audio_io.to_wav), so the
    simple stdlib `wave` reader is sufficient.
    """
    import numpy as np
    import torch

    with wave.open(wav_path, "rb") as w:
        n_channels = w.getnchannels()
        sample_rate = w.getframerate()
        raw = w.readframes(w.getnframes())

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).T  # (channel, time)
    else:
        data = data.reshape(1, -1)
    waveform = torch.from_numpy(data.copy())
    return {"waveform": waveform, "sample_rate": sample_rate}


def diarize(wav_path, hf_token, num_speakers=None, device="auto", progress=False):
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
        token=hf_token,
    )

    resolved = _resolve_device(device)
    if resolved == "cuda":
        import torch
        pipeline.to(torch.device("cuda"))

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    audio = _load_waveform(wav_path)
    if progress:
        # pyannote ships a hook that prints per-step progress bars to stderr.
        from pyannote.audio.pipelines.utils.hook import ProgressHook
        with ProgressHook() as hook:
            result = pipeline(audio, hook=hook, **kwargs)
    else:
        result = pipeline(audio, **kwargs)
    # pyannote 4.x returns a DiarizeOutput wrapper; 3.x returns the Annotation
    # directly. Unwrap to the Annotation either way.
    annotation = getattr(result, "speaker_diarization", result)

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
