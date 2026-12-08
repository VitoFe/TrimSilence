"""Export cut lists and subtitles for review or for an editor (NLE)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from .segments import Piece, Segment
from .transcribe import Cue

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import Analysis

__all__ = [
    "to_timecode",
    "srt_time",
    "write_json",
    "write_edl",
    "write_audacity_labels",
    "write_srt",
    "write_vtt",
    "EXPORT_FORMATS",
]

EXPORT_FORMATS = ("json", "edl", "labels", "srt", "vtt")


def to_timecode(seconds: float, fps: int) -> str:
    """Non-drop-frame SMPTE timecode ``HH:MM:SS:FF``."""
    frames = int(round(seconds * fps))
    ff = frames % fps
    total = frames // fps
    return f"{total // 3600:02d}:{(total // 60) % 60:02d}:{total % 60:02d}:{ff:02d}"


def srt_time(seconds: float, sep: str = ",") -> str:
    ms = max(0, int(round(seconds * 1000)))
    return f"{ms // 3_600_000:02d}:{(ms // 60_000) % 60:02d}:{(ms // 1000) % 60:02d}{sep}{ms % 1000:03d}"


def write_json(analysis: Analysis, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(analysis.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_edl(
    pieces: Sequence[Piece],
    path,
    clip_name: str,
    frame_rate: Optional[Fraction] = None,
    has_video: bool = True,
    title: Optional[str] = None,
) -> Path:
    """CMX3600 edit decision list, importable by DaVinci Resolve, Premiere and others.

    Uses non-drop-frame timecode at the nearest integer frame rate. Sped-up pieces
    carry an ``M2`` motion effect line.
    """
    fps = int(round(float(frame_rate))) if frame_rate else 25
    reel = "AX"
    track = "B" if has_video else "A"
    lines = [f"TITLE: {title or Path(clip_name).stem}", "FCM: NON-DROP FRAME", ""]
    record = 0.0
    for i, p in enumerate(pieces, start=1):
        rec_out = record + p.output_duration
        lines.append(
            f"{i:03d}  {reel:<8} {track:<5} C        "
            f"{to_timecode(p.start, fps)} {to_timecode(p.end, fps)} "
            f"{to_timecode(record, fps)} {to_timecode(rec_out, fps)}"
        )
        if abs(p.speed - 1.0) > 1e-6:
            lines.append(f"M2   {reel:<8} {fps * p.speed:05.1f}                {to_timecode(p.start, fps)}")
        lines.append(f"* FROM CLIP NAME: {Path(clip_name).name}")
        lines.append("")
        record = rec_out
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_audacity_labels(removed: Sequence[Segment], path, fillers: Sequence[Segment] = ()) -> Path:
    """Label track (File > Import > Labels in Audacity) marking what was removed."""
    rows = [(s.start, s.end, "silence") for s in removed] + [(s.start, s.end, "filler") for s in fillers]
    rows.sort()
    path = Path(path)
    path.write_text("".join(f"{a:.6f}\t{b:.6f}\t{label}\n" for a, b, label in rows), encoding="utf-8")
    return path


def write_srt(cues: Sequence[Cue], path) -> Path:
    blocks = [f"{i}\n{srt_time(c.start)} --> {srt_time(c.end)}\n{c.text}\n" for i, c in enumerate(cues, start=1)]
    path = Path(path)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def write_vtt(cues: Sequence[Cue], path) -> Path:
    blocks = [f"{srt_time(c.start, '.')} --> {srt_time(c.end, '.')}\n{c.text}\n" for c in cues]
    path = Path(path)
    path.write_text("WEBVTT\n\n" + "\n".join(blocks), encoding="utf-8")
    return path
