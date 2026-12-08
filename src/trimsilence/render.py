"""Render the edit with a single ffmpeg filter graph (trim/atrim + concat).

Compared with MoviePy this decodes the input once, keeps audio sample-accurate,
snaps every cut to a video frame so audio and video never drift apart, and fades
the audio for a few milliseconds at each cut so jump cuts do not click.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from .media import FFmpegError, MediaInfo, ffmpeg_version, find_ffmpeg
from .segments import Piece

log = logging.getLogger(__name__)

__all__ = ["EncodeOptions", "AUDIO_EXTENSIONS", "is_audio_output", "build_filtergraph", "render"]

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif"}
_AUDIO_CODEC_BY_EXT = {
    ".mp4": "aac", ".mov": "aac", ".m4v": "aac", ".mkv": "aac", ".m4a": "aac", ".aac": "aac",
    ".mp3": "libmp3lame", ".wav": "pcm_s16le", ".aiff": "pcm_s16be", ".aif": "pcm_s16be",
    ".flac": "flac", ".webm": "libopus", ".opus": "libopus", ".ogg": "libvorbis", ".oga": "libvorbis",
}  # fmt: skip
_LOSSY_AUDIO = {"aac", "libmp3lame", "libopus", "libvorbis", "libfdk_aac"}


@dataclass
class EncodeOptions:
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    crf: Optional[int] = None
    preset: Optional[str] = None
    audio_bitrate: Optional[str] = None
    fade: float = 0.008  # seconds of audio fade-in/out at every cut
    extra_args: Sequence[str] = field(default_factory=tuple)


def is_audio_output(path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def _atempo(speed: float) -> List[str]:
    """atempo accepts 0.5..100 per instance; chain instances for larger factors."""
    out = []
    while speed > 100.0:
        out.append("atempo=100")
        speed /= 100.0
    while speed < 0.5:
        out.append("atempo=0.5")
        speed /= 0.5
    if abs(speed - 1.0) > 1e-6:
        out.append(f"atempo={speed:.6g}")
    return out


def build_filtergraph(pieces: Sequence[Piece], info: MediaInfo, with_video: bool, fade: float = 0.008) -> str:
    """Build the filter graph text; outputs are labelled ``[vout]`` and ``[aout]``."""
    if not pieces:
        raise ValueError("nothing to render: every part of the input would be removed")
    n = len(pieces)
    offset = info.audio_offset
    lines: List[str] = []
    if with_video:
        lines.append(f"[0:v:0]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
    lines.append(f"[0:a:0]asplit={n}" + "".join(f"[as{i}]" for i in range(n)))
    for i, p in enumerate(pieces):
        start, end = p.start + offset, p.end + offset
        if with_video:
            v = f"[vs{i}]trim=start={start:.6f}:end={end:.6f},"
            if abs(p.speed - 1.0) > 1e-6:
                v += f"setpts=(PTS-STARTPTS)/{p.speed:.6g}"
                if info.frame_rate:
                    v += f",fps={info.frame_rate.numerator}/{info.frame_rate.denominator}"
            else:
                v += "setpts=PTS-STARTPTS"
            lines.append(v + f"[v{i}]")
        chain = [f"atrim=start={start:.6f}:end={end:.6f}", "asetpts=PTS-STARTPTS"] + _atempo(p.speed)
        out_dur = p.output_duration
        if fade > 0 and out_dur > 4 * fade:
            chain.append(f"afade=t=in:st=0:d={fade:.4f}")
            chain.append(f"afade=t=out:st={out_dur - fade:.6f}:d={fade:.4f}")
        lines.append(f"[as{i}]" + ",".join(chain) + f"[a{i}]")
    pads = "".join((f"[v{i}][a{i}]" if with_video else f"[a{i}]") for i in range(n))
    lines.append(f"{pads}concat=n={n}:v={1 if with_video else 0}:a=1" + ("[vout][aout]" if with_video else "[aout]"))
    return ";\n".join(lines)


def _encoder_args(output: Path, with_video: bool, opts: EncodeOptions) -> List[str]:
    ext = output.suffix.lower()
    args: List[str] = []
    if with_video:
        vcodec = opts.video_codec or ("libvpx-vp9" if ext == ".webm" else "libx264")
        args += ["-c:v", vcodec]
        if vcodec in ("libx264", "libx265"):
            args += ["-crf", str(opts.crf if opts.crf is not None else 18), "-preset", opts.preset or "medium"]
        elif vcodec == "libvpx-vp9":
            args += ["-crf", str(opts.crf if opts.crf is not None else 32), "-b:v", "0", "-row-mt", "1"]
        else:
            if opts.crf is not None:
                args += ["-crf", str(opts.crf)]
            if opts.preset:
                args += ["-preset", opts.preset]
        if ext in (".mp4", ".mov", ".m4v"):
            args += ["-movflags", "+faststart"]
    else:
        args += ["-vn"]
    acodec = opts.audio_codec or _AUDIO_CODEC_BY_EXT.get(ext)
    if acodec:
        args += ["-c:a", acodec]
    if acodec in _LOSSY_AUDIO or opts.audio_bitrate:
        args += ["-b:a", opts.audio_bitrate or ("128k" if acodec == "libopus" else "192k")]
    return args


def render(
    input_path,
    output_path,
    pieces: Sequence[Piece],
    info: MediaInfo,
    options: Optional[EncodeOptions] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Path:
    """Write the edited media to ``output_path``."""
    options = options or EncodeOptions()
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("output must be different from the input")
    if not info.has_audio:
        raise ValueError("the input has no audio stream")
    with_video = info.has_video and not is_audio_output(output_path)
    graph = build_filtergraph(pieces, info, with_video, options.fade)
    total = sum(p.output_duration for p in pieces)

    ffmpeg, _ = find_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, script = tempfile.mkstemp(prefix="trimsilence_", suffix=".ffgraph")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(graph)
        graph_opt = ["-/filter_complex", script] if ffmpeg_version() >= (7, 0) else ["-filter_complex_script", script]
        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", str(input_path), *graph_opt]
        if with_video:
            cmd += ["-map", "[vout]"]
        cmd += ["-map", "[aout]", "-map_metadata", "0", "-map_chapters", "-1", "-sn", "-dn"]
        cmd += _encoder_args(output_path, with_video, options)
        cmd += list(options.extra_args)
        cmd += ["-progress", "pipe:1", "-nostats", str(output_path)]
        log.debug("ffmpeg command: %s", " ".join(cmd))
        _run_with_progress(cmd, total, progress)
    finally:
        try:
            os.remove(script)
        except OSError:
            pass
    return output_path


def _run_with_progress(cmd: List[str], total: float, progress: Optional[Callable[[float], None]]) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    stderr_tail: deque = deque(maxlen=40)
    reader = threading.Thread(target=lambda: stderr_tail.extend(proc.stderr), daemon=True)
    reader.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        key, _, value = line.strip().partition("=")
        if progress and key == "out_time_us" and value.isdigit() and total > 0:
            progress(min(1.0, int(value) / 1e6 / total))
    proc.wait()
    reader.join(timeout=5)
    if proc.returncode != 0:
        raise FFmpegError("ffmpeg failed:\n" + "".join(stderr_tail).strip())
    if progress:
        progress(1.0)
