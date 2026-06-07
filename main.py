"""CLI: transcribe audio with speaker labels."""

import argparse
import os
import sys

from dotenv import load_dotenv

from speaker_transcribe.audio_io import FfmpegNotFoundError
from speaker_transcribe.diarize import MissingTokenError
from speaker_transcribe.formatters import to_txt, to_json, to_srt
from speaker_transcribe.pipeline import run

FORMATTERS = {"txt": to_txt, "json": to_json, "srt": to_srt}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Transcribe English audio with anonymous speaker labels."
    )
    p.add_argument("audio", help="Path to the audio file (mp3/wav/m4a/...).")
    p.add_argument("--model", default="small",
                   choices=["tiny", "base", "small", "medium", "large-v3"],
                   help="Whisper model size (default: small).")
    p.add_argument("--formats", default="txt,json,srt",
                   help="Comma-separated: txt,json,srt (default: all).")
    p.add_argument("--outdir", default="./output",
                   help="Output directory (default: ./output).")
    p.add_argument("--speakers", type=int, default=None,
                   help="Exact number of speakers if known.")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda"],
                   help="Compute device (default: auto).")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress output (shown by default).")
    return p.parse_args(argv)


def main(argv=None):
    load_dotenv()
    args = parse_args(argv)

    hf_token = os.getenv("HF_TOKEN")

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    for f in formats:
        if f not in FORMATTERS:
            print(f"Unknown format: {f}. Valid: txt, json, srt.", file=sys.stderr)
            return 2

    try:
        lines = run(
            args.audio,
            hf_token=hf_token,
            model_size=args.model,
            device=args.device,
            num_speakers=args.speakers,
            progress=not args.quiet,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except FfmpegNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except MissingTokenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not lines:
        print("Warning: no speech detected; writing empty output.", file=sys.stderr)

    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.audio))[0]
    for f in formats:
        content = FORMATTERS[f](lines)
        out_path = os.path.join(args.outdir, f"{base}.{f}")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Wrote {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
