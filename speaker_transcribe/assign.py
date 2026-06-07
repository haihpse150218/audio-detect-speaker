"""Assign each transcript segment to the most-overlapping speaker."""

from collections import defaultdict

from speaker_transcribe.types import UNKNOWN_SPEAKER


def overlap(a_start, a_end, b_start, b_end):
    """Seconds of overlap between [a_start, a_end] and [b_start, b_end]."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers(segments, turns):
    """Return Lines: each segment labeled with its max-overlap speaker.

    segments: list of {"start", "end", "text"}
    turns:    list of {"start", "end", "speaker"}
    returns:  list of {"start", "end", "speaker", "text"}
    """
    lines = []
    for seg in segments:
        totals = defaultdict(float)
        for turn in turns:
            ov = overlap(seg["start"], seg["end"], turn["start"], turn["end"])
            if ov > 0:
                totals[turn["speaker"]] += ov

        if totals:
            speaker = max(totals, key=totals.get)
        else:
            speaker = UNKNOWN_SPEAKER

        lines.append({
            "start": seg["start"],
            "end": seg["end"],
            "speaker": speaker,
            "text": seg["text"],
        })
    return lines
