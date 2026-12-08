"""Backward-compatible entry point for the original script.

    python trim_silence.py input.mp4 output.mp4 [--threshold -40]

This keeps the old interface (energy detector with a fixed dB threshold) but runs
the new pipeline. For everything else use the ``trimsilence`` command.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trimsilence.cli import main  # noqa: E402


def legacy_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Detect and remove silence from a video file.")
    parser.add_argument("input", help="path to input video file")
    parser.add_argument("output", help="path to output video file")
    parser.add_argument(
        "--threshold", type=float, default=-40, help="threshold for silence detection in dB (default: -40)"
    )
    args = parser.parse_args(argv)
    return main([args.input, "-o", args.output, "--detector", "energy", "--energy-threshold", str(args.threshold)])


if __name__ == "__main__":
    sys.exit(legacy_main())
