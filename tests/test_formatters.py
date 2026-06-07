import json

from speaker_transcribe.formatters import (
    friendly_names,
    to_txt,
    to_json,
    to_srt,
    _srt_timestamp,
)

LINES = [
    {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00", "text": "Hello there."},
    {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_00", "text": "How are you?"},
    {"start": 3.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "I'm good."},
]


def test_friendly_names_orders_by_first_appearance():
    mapping = friendly_names(LINES)
    assert mapping == {"SPEAKER_00": "Speaker 1", "SPEAKER_01": "Speaker 2"}


def test_friendly_names_keeps_unknown():
    lines = [{"start": 0, "end": 1, "speaker": "UNKNOWN", "text": "x"}]
    assert friendly_names(lines) == {"UNKNOWN": "Unknown"}


def test_to_txt_merges_consecutive_same_speaker():
    out = to_txt(LINES)
    assert out == (
        "[Speaker 1] Hello there. How are you?\n"
        "[Speaker 2] I'm good."
    )


def test_to_json_has_friendly_and_raw_speaker():
    out = to_json(LINES)
    data = json.loads(out)
    assert data[0]["speaker"] == "Speaker 1"
    assert data[0]["speaker_id"] == "SPEAKER_00"
    assert data[0]["start"] == 0.0
    assert data[0]["text"] == "Hello there."


def test_srt_timestamp_format():
    assert _srt_timestamp(0.0) == "00:00:00,000"
    assert _srt_timestamp(3.5) == "00:00:03,500"
    assert _srt_timestamp(3661.250) == "01:01:01,250"


def test_to_srt_structure():
    out = to_srt(LINES)
    blocks = out.strip().split("\n\n")
    assert len(blocks) == 3
    first = blocks[0].split("\n")
    assert first[0] == "1"
    assert first[1] == "00:00:00,000 --> 00:00:01,500"
    assert first[2] == "[Speaker 1] Hello there."


def test_empty_input():
    assert to_txt([]) == ""
    assert json.loads(to_json([])) == []
    assert to_srt([]) == ""
