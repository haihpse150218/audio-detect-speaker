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
