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
