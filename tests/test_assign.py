from speaker_transcribe.assign import overlap, assign_speakers


def test_overlap_full():
    assert overlap(0.0, 2.0, 0.0, 2.0) == 2.0


def test_overlap_partial():
    assert overlap(0.0, 2.0, 1.0, 3.0) == 1.0


def test_overlap_none():
    assert overlap(0.0, 1.0, 2.0, 3.0) == 0.0


def test_overlap_touching_is_zero():
    assert overlap(0.0, 1.0, 1.0, 2.0) == 0.0


def test_assign_single_speaker():
    segments = [{"start": 0.0, "end": 2.0, "text": "hello"}]
    turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert lines == [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "hello"}
    ]


def test_assign_picks_max_overlap():
    # segment 0-3 overlaps SPEAKER_00 for 1s, SPEAKER_01 for 2s -> SPEAKER_01
    segments = [{"start": 0.0, "end": 3.0, "text": "hi there"}]
    turns = [
        {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 3.0, "speaker": "SPEAKER_01"},
    ]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "SPEAKER_01"


def test_assign_sums_multiple_turns_per_speaker():
    # SPEAKER_00 appears twice (0.4+0.4=0.8 total) vs SPEAKER_01 once (0.5)
    segments = [{"start": 0.0, "end": 2.0, "text": "x"}]
    turns = [
        {"start": 0.0, "end": 0.4, "speaker": "SPEAKER_00"},
        {"start": 0.5, "end": 1.0, "speaker": "SPEAKER_01"},
        {"start": 1.0, "end": 1.4, "speaker": "SPEAKER_00"},
    ]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "SPEAKER_00"


def test_assign_no_overlap_is_unknown():
    segments = [{"start": 5.0, "end": 6.0, "text": "lonely"}]
    turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert lines[0]["speaker"] == "UNKNOWN"


def test_assign_empty_turns_all_unknown():
    segments = [{"start": 0.0, "end": 1.0, "text": "a"}]
    lines = assign_speakers(segments, [])
    assert lines[0]["speaker"] == "UNKNOWN"


def test_assign_preserves_order_and_text():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "first"},
        {"start": 1.0, "end": 2.0, "text": "second"},
    ]
    turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    lines = assign_speakers(segments, turns)
    assert [l["text"] for l in lines] == ["first", "second"]
