"""Progress reporting helpers (printed to stderr, never to output files)."""


def format_progress(label, current, total):
    """Format a one-line progress string.

    With a known total: ``"<label>:  45.2% (123s/272s)"`` (percentage clamped
    to 100). Without a usable total: ``"<label>: 123s"``.
    """
    if not total or total <= 0:
        return f"{label}: {current:.0f}s"
    pct = min(100.0, current / total * 100.0)
    return f"{label}: {pct:5.1f}% ({current:.0f}s/{total:.0f}s)"
