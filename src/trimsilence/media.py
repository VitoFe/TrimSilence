"""Thin wrappers around ffmpeg/ffprobe for probing and decoding media."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

__all__ = ["FFmpegError", "MediaInfo", "find_ffmpeg", "ffmpeg_version", "probe", "load_audio"]

ANALYSIS_SAMPLE_RATE = 16000


class FFmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe is missing or fails."""


def _which(name: str, env_var: str) -> Optional[str]:
    override = os.environ.get(env_var)
    if override:
        return override
    return shutil.which(name)


@cache
def find_ffmpeg() -> Tuple[str, str]:
    """Locate ``ffmpeg`` and ``ffprobe`` (override with TRIMSILENCE_FFMPEG / TRIMSILENCE_FFPROBE)."""
    ffmpeg = _which("ffmpeg", "TRIMSILENCE_FFMPEG")
    ffprobe = _which("ffprobe", "TRIMSILENCE_FFPROBE")
    if not ffmpeg or not ffprobe:
        raise FFmpegError(
            "ffmpeg and ffprobe are required but were not found on PATH. Install them from "
            "https://ffmpeg.org/download.html (e.g. `winget install ffmpeg`, `brew install ffmpeg`, "
            "`sudo apt install ffmpeg`) or point TRIMSILENCE_FFMPEG / TRIMSILENCE_FFPROBE at them."
        )
    return ffmpeg, ffprobe


@cache
def ffmpeg_version() -> Tuple[int, int]:
    """Major/minor version of ffmpeg; git builds without a release number count as new."""
    ffmpeg, _ = find_ffmpeg()
    out = subprocess.run([ffmpeg, "-hide_banner", "-version"], capture_output=True, text=True).stdout
    match = re.search(r"version\s+n?(\d+)\.(\d+)", out)
    return (int(match.group(1)), int(match.group(2))) if match else (99, 0)


def _parse_rate(rate: Optional[str]) -> Optional[Fraction]:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        value = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class MediaInfo:
    """What the pipeline needs to know about an input file."""

    path: Path
    duration: float
    has_video: bool
    has_audio: bool
    frame_rate: Optional[Fraction] = None
    width: int = 0
    height: int = 0
    sample_rate: int = 0
    channels: int = 0
    audio_offset: float = 0.0  # where the audio starts on the filter-graph timeline

    @property
    def fps(self) -> Optional[float]:
        return float(self.frame_rate) if self.frame_rate else None


def probe(path) -> MediaInfo:
    """Read stream layout and timing with ffprobe."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    _, ffprobe = find_ffmpeg()
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    durations = [_float(data.get("format", {}).get("duration"))]
    durations += [_float(s.get("duration")) for s in (video, audio) if s]
    duration = max(durations)

    starts = [_float(s.get("start_time")) for s in (video, audio) if s]
    first = min(starts) if starts else 0.0

    info = MediaInfo(path=path, duration=duration, has_video=video is not None, has_audio=audio is not None)
    if video:
        info.frame_rate = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
        info.width = int(video.get("width") or 0)
        info.height = int(video.get("height") or 0)
    if audio:
        info.sample_rate = int(audio.get("sample_rate") or 0)
        info.channels = int(audio.get("channels") or 0)
        info.audio_offset = max(0.0, _float(audio.get("start_time")) - first)
    return info


def load_audio(path, sample_rate: int = ANALYSIS_SAMPLE_RATE, stream: int = 0) -> np.ndarray:
    """Decode one audio stream to mono float32 PCM at ``sample_rate`` using ffmpeg."""
    ffmpeg, _ = find_ffmpeg()
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-v", "error",
        "-i", str(path),
        "-map", f"0:a:{stream}",
        "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip()
        raise FFmpegError(f"could not decode audio from {path}: {msg}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
