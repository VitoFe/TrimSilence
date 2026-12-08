"""TrimSilence: remove silences and filler words from video and audio.

Speech is found with a pluggable detector (classic loudness with automatic
thresholding, or neural voice activity detectors such as Silero VAD and TEN VAD),
filler words are found with Whisper word timestamps, and the edit is rendered
with a single ffmpeg filter graph.

>>> from trimsilence import trim
>>> analysis = trim("talk.mp4", "talk_trimmed.mp4", detector="silero")  # doctest: +SKIP
>>> analysis.stats()["saved_percent"]  # doctest: +SKIP
23.4
"""

__version__ = "2.0.0"

from .pipeline import Analysis, TrimConfig, analyze, build_pieces, render_analysis, trim  # noqa: E402
from .render import EncodeOptions  # noqa: E402
from .segments import Piece, Segment, Timeline  # noqa: E402

__all__ = [
    "__version__",
    "Analysis",
    "TrimConfig",
    "EncodeOptions",
    "Piece",
    "Segment",
    "Timeline",
    "analyze",
    "build_pieces",
    "render_analysis",
    "trim",
]
