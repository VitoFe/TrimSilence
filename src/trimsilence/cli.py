"""Command-line interface: ``trimsilence INPUT [-o OUTPUT] [options]``."""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .detectors import REGISTRY, available_detectors
from .exporters import EXPORT_FORMATS, write_audacity_labels, write_edl, write_json, write_srt, write_vtt
from .media import FFmpegError
from .pipeline import Analysis, TrimConfig, analyze, default_output_path, render_analysis
from .render import EncodeOptions
from .transcribe import build_cues

log = logging.getLogger("trimsilence")

_EXPORT_SUFFIX = {"json": ".json", "edl": ".edl", "labels": ".labels.txt", "srt": ".srt", "vtt": ".vtt"}


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}" if h else f"{int(m)}:{s:04.1f}"


def _csv(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="trimsilence",
        description="Remove silences (and optionally filler words) from video and audio files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Examples:\n"
        "  trimsilence talk.mp4\n"
        "  trimsilence talk.mp4 -o short.mp4 --detector silero --remove-fillers --language en\n"
        "  trimsilence lecture.mp4 --mode speed --silence-speed 6 --export srt,edl\n"
        "  trimsilence podcast.wav --dry-run --export json --plot",
    )
    p.add_argument("inputs", nargs="*", metavar="INPUT", help="input video or audio file(s)")
    p.add_argument("-o", "--output", help="output file, or a directory when several inputs are given")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--list-detectors", action="store_true", help="show detectors and whether they are installed")
    p.add_argument("-v", "--verbose", action="count", default=0, help="more logging (-vv for debug)")
    p.add_argument("-q", "--quiet", action="store_true", help="only print errors")

    d = p.add_argument_group("speech detection")
    d.add_argument(
        "-d",
        "--detector",
        default="auto",
        help="auto | energy | silero | ten, or several joined by '+' to fuse them (e.g. silero+ten)",
    )
    d.add_argument("-t", "--threshold", type=float, default=0.5, help="speech probability that starts speech")
    d.add_argument("--neg-threshold", type=float, help="probability that ends speech (default: threshold - 0.15)")
    d.add_argument(
        "--energy-threshold",
        type=float,
        metavar="DB",
        help="fixed silence level in dBFS for the energy detector (default: automatic via Otsu's method)",
    )

    e = p.add_argument_group("editing")
    e.add_argument("--min-silence", type=float, default=0.4, help="shortest silence (s) that gets removed")
    e.add_argument("--min-speech", type=float, default=0.1, help="ignore speech bursts shorter than this (s)")
    e.add_argument("--padding", type=float, default=0.12, help="context (s) kept before and after speech")
    e.add_argument("--no-refine", action="store_true", help="do not snap cuts to the nearest quiet frame")
    e.add_argument("--mode", choices=("cut", "speed"), default="cut", help="cut silences or fast-forward them")
    e.add_argument("--silence-speed", type=float, default=8.0, help="playback speed of silences in --mode speed")

    w = p.add_argument_group("transcription (needs trimsilence[whisper])")
    w.add_argument("--remove-fillers", action="store_true", help="also cut filler words (um, uh, ehm, äh, ...)")
    w.add_argument("--filler-words", type=_csv, default=[], help="extra comma-separated filler words, e.g. 'like,so'")
    w.add_argument("--whisper-model", default="small", help="faster-whisper model name or Hugging Face repo id")
    w.add_argument("--language", help="spoken language code (e.g. en, it); improves filler recall")
    w.add_argument("--device", default="auto", help="auto, cpu or cuda")
    w.add_argument("--compute-type", default="auto", help="CTranslate2 compute type (auto, int8, float16, ...)")

    o = p.add_argument_group("output")
    o.add_argument("-n", "--dry-run", action="store_true", help="analyse and export only; do not render media")
    o.add_argument(
        "--export",
        type=_csv,
        default=[],
        metavar="FORMATS",
        help=f"comma-separated side files to write next to the output: {', '.join(EXPORT_FORMATS)}",
    )
    o.add_argument("--plot", nargs="?", const="", metavar="PNG", help="save a diagnostic plot (needs matplotlib)")

    c = p.add_argument_group("encoding")
    c.add_argument("--video-codec", help="ffmpeg video encoder (default: libx264, or libvpx-vp9 for .webm)")
    c.add_argument("--audio-codec", help="ffmpeg audio encoder (default: chosen from the output extension)")
    c.add_argument("--crf", type=int, help="video quality, lower is better (default: 18 for x264/x265)")
    c.add_argument("--preset", help="encoder preset, e.g. veryfast, medium, slow")
    c.add_argument("--audio-bitrate", help="e.g. 192k")
    c.add_argument("--fade-ms", type=float, default=8.0, help="audio fade at every cut to avoid clicks (ms)")
    c.add_argument("--ffmpeg-args", default="", help="extra arguments passed to ffmpeg before the output file")
    return p


def _config_from_args(args: argparse.Namespace) -> TrimConfig:
    wants_subtitles = any(f in ("srt", "vtt") for f in args.export)
    return TrimConfig(
        detector=args.detector,
        threshold=args.threshold,
        neg_threshold=args.neg_threshold,
        energy_threshold_db=args.energy_threshold,
        min_silence=args.min_silence,
        min_speech=args.min_speech,
        padding=args.padding,
        refine_radius=0.0 if args.no_refine else 0.05,
        mode=args.mode,
        silence_speed=args.silence_speed,
        remove_fillers=args.remove_fillers,
        filler_words=tuple(args.filler_words),
        transcribe=wants_subtitles,
        whisper_model=args.whisper_model,
        language=args.language,
        device=args.device,
        compute_type=args.compute_type,
    )


def _encode_from_args(args: argparse.Namespace) -> EncodeOptions:
    return EncodeOptions(
        video_codec=args.video_codec,
        audio_codec=args.audio_codec,
        crf=args.crf,
        preset=args.preset,
        audio_bitrate=args.audio_bitrate,
        fade=max(0.0, args.fade_ms) / 1000.0,
        extra_args=tuple(shlex.split(args.ffmpeg_args, posix=(sys.platform != "win32"))),
    )


def _print_detectors() -> None:
    for name, (ok, why) in available_detectors().items():
        status = "installed" if ok else f"not installed: {why}"
        print(f"  {name:<8} {REGISTRY[name].description}\n           [{status}]")
    print("  auto     best installed of: silero, ten, energy")


class _Progress:
    def __init__(self, label: str, enabled: bool):
        self.label, self.enabled, self.last = label, enabled, -1

    def __call__(self, fraction: float) -> None:
        if not self.enabled:
            return
        pct = int(fraction * 100)
        if pct == self.last:
            return
        self.last = pct
        bar = "#" * (pct // 4)
        sys.stderr.write(f"\r  {self.label} [{bar:<25}] {pct:3d}%")
        if pct >= 100:
            sys.stderr.write("\n")
        sys.stderr.flush()


def _exports(analysis: Analysis, base: Path, formats: Sequence[str]) -> List[Path]:
    written = []
    for fmt in formats:
        target = base.with_name(base.stem + _EXPORT_SUFFIX[fmt])
        if fmt == "json":
            written.append(write_json(analysis, target))
        elif fmt == "edl":
            info = analysis.info
            written.append(write_edl(analysis.pieces, target, analysis.input.name, info.frame_rate, info.has_video))
        elif fmt == "labels":
            written.append(write_audacity_labels(analysis.removed, target, analysis.filler_segments))
        elif fmt in ("srt", "vtt"):
            if analysis.transcript is None:
                log.warning("skipping %s export: no transcript", fmt)
                continue
            cues = build_cues(analysis.transcript.words, analysis.timeline)
            written.append((write_srt if fmt == "srt" else write_vtt)(cues, target))
    return written


def process(path: Path, output: Optional[Path], args: argparse.Namespace) -> Analysis:
    config = _config_from_args(args)
    analysis = analyze(path, config)
    stats = analysis.stats()
    out_path = output or default_output_path(path)

    if not args.quiet:
        msg = (
            f"{path.name}: {_fmt_time(stats['input_duration'])} -> {_fmt_time(stats['output_duration'])} "
            f"(removed {_fmt_time(stats['saved_seconds'])}, {stats['saved_percent']:.1f}%) "
            f"in {stats['pieces']} pieces [{analysis.detector}]"
        )
        if analysis.config.remove_fillers:
            msg += f", {stats['fillers_removed']} fillers"
        print(msg)

    if not args.dry_run:
        progress = _Progress("rendering", enabled=not args.quiet and sys.stderr.isatty())
        render_analysis(analysis, out_path, _encode_from_args(args), progress)
        if not args.quiet:
            print(f"  wrote {out_path}")

    for written in _exports(analysis, out_path, args.export):
        if not args.quiet:
            print(f"  wrote {written}")
    if args.plot is not None:
        from .plot import plot_analysis

        plot_path = Path(args.plot) if args.plot else out_path.with_name(out_path.stem + ".png")
        if len(args.inputs) > 1 and args.plot:
            plot_path = plot_path.with_name(f"{path.stem}_{plot_path.name}")
        plot_analysis(analysis, plot_path)
        if not args.quiet:
            print(f"  wrote {plot_path}")
    return analysis


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    level = logging.ERROR if args.quiet else (logging.WARNING, logging.INFO, logging.DEBUG)[min(args.verbose, 2)]
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    if args.list_detectors:
        _print_detectors()
        return 0
    if not args.inputs:
        parser.error("no input given")
    bad = [f for f in args.export if f not in EXPORT_FORMATS]
    if bad:
        parser.error(f"unknown export format(s): {', '.join(bad)} (choose from {', '.join(EXPORT_FORMATS)})")

    inputs = [Path(i) for i in args.inputs]
    out_dir: Optional[Path] = None
    if len(inputs) > 1:
        if args.output:
            out_dir = Path(args.output)
            if out_dir.suffix:
                parser.error("with several inputs, --output must be a directory")
            out_dir.mkdir(parents=True, exist_ok=True)
    elif args.output and Path(args.output).is_dir():
        out_dir = Path(args.output)

    failures = 0
    for path in inputs:
        if out_dir is not None:
            output = out_dir / default_output_path(path).name
        else:
            output = Path(args.output) if args.output else None
        try:
            process(path, output, args)
        except (FFmpegError, FileNotFoundError, ValueError, RuntimeError) as exc:
            failures += 1
            log.error("%s: %s", path, exc)
            if args.verbose >= 2:
                raise
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
