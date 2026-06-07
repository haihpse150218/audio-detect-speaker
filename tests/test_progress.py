from speaker_transcribe.progress import format_progress


def test_basic_percentage():
    assert format_progress("Transcribing", 123, 272) == "Transcribing:  45.2% (123s/272s)"


def test_low_percentage_is_padded():
    assert format_progress("X", 10, 100) == "X:  10.0% (10s/100s)"


def test_clamps_over_100():
    assert format_progress("X", 300, 272) == "X: 100.0% (300s/272s)"


def test_zero_total_omits_percentage():
    assert format_progress("Transcribing", 123, 0) == "Transcribing: 123s"


def test_none_total_omits_percentage():
    assert format_progress("Transcribing", 50, None) == "Transcribing: 50s"
