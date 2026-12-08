"""Time-interval algebra used throughout the pipeline.

All times are in seconds on the *input* timeline. Lists of segments returned by the
helpers in this module are always sorted, non-overlapping and non-empty.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Segment",
    "Piece",
    "Timeline",
    "normalize",
    "merge_close",
    "remove_short",
    "pad",
    "invert",
    "subtract",
    "snap",
    "total_duration",
]

_EPS = 1e-9


@dataclass(frozen=True)
class Segment:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_list(self, ndigits: int = 3) -> List[float]:
        return [round(self.start, ndigits), round(self.end, ndigits)]


def normalize(segments: Iterable[Segment], total: Optional[float] = None) -> List[Segment]:
    """Sort, clip to ``[0, total]``, drop empty intervals and merge overlaps."""
    items = []
    for seg in segments:
        start, end = max(0.0, seg.start), seg.end
        if total is not None:
            end = min(end, total)
        if end - start > _EPS:
            items.append((start, end))
    items.sort()
    merged: List[List[float]] = []
    for start, end in items:
        if merged and start <= merged[-1][1] + _EPS:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [Segment(s, e) for s, e in merged]


def merge_close(segments: Sequence[Segment], max_gap: float) -> List[Segment]:
    """Merge neighbours separated by a gap shorter than ``max_gap`` seconds."""
    out: List[Segment] = []
    for seg in normalize(segments):
        if out and seg.start - out[-1].end < max_gap:
            out[-1] = Segment(out[-1].start, seg.end)
        else:
            out.append(seg)
    return out


def remove_short(segments: Sequence[Segment], min_duration: float) -> List[Segment]:
    """Drop segments shorter than ``min_duration`` seconds."""
    return [s for s in normalize(segments) if s.duration >= min_duration]


def pad(segments: Sequence[Segment], before: float, after: float, total: float) -> List[Segment]:
    """Grow every segment by ``before``/``after`` seconds (clipped to the timeline)."""
    return normalize((Segment(s.start - before, s.end + after) for s in segments), total)


def invert(segments: Sequence[Segment], total: float) -> List[Segment]:
    """Return the complement of ``segments`` inside ``[0, total]``."""
    out: List[Segment] = []
    cursor = 0.0
    for seg in normalize(segments, total):
        if seg.start - cursor > _EPS:
            out.append(Segment(cursor, seg.start))
        cursor = seg.end
    if total - cursor > _EPS:
        out.append(Segment(cursor, total))
    return out


def subtract(segments: Sequence[Segment], cuts: Sequence[Segment]) -> List[Segment]:
    """Remove every interval in ``cuts`` from ``segments``."""
    cuts = normalize(cuts)
    out: List[Segment] = []
    for seg in normalize(segments):
        start = seg.start
        for cut in cuts:
            if cut.end <= start or cut.start >= seg.end:
                continue
            if cut.start > start:
                out.append(Segment(start, cut.start))
            start = max(start, cut.end)
            if start >= seg.end:
                break
        if seg.end - start > _EPS:
            out.append(Segment(start, seg.end))
    return out


def snap(segments: Sequence[Segment], step: float, total: Optional[float] = None) -> List[Segment]:
    """Round boundaries to a grid (e.g. video frames) so audio and video cut identically."""
    if step <= 0:
        return normalize(segments, total)
    snapped = (Segment(round(s.start / step) * step, round(s.end / step) * step) for s in segments)
    return normalize(snapped, total)


def total_duration(segments: Iterable[Segment]) -> float:
    return float(sum(s.duration for s in segments))


@dataclass(frozen=True)
class Piece:
    """A section of the input that goes into the output, played at ``speed``."""

    start: float
    end: float
    speed: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def output_duration(self) -> float:
        return self.duration / self.speed


class Timeline:
    """Maps input timestamps to output timestamps for a list of :class:`Piece`."""

    def __init__(self, pieces: Sequence[Piece]):
        self.pieces: List[Piece] = sorted(pieces, key=lambda p: p.start)
        self._starts = [p.start for p in self.pieces]
        self._out_starts: List[float] = []
        acc = 0.0
        for p in self.pieces:
            self._out_starts.append(acc)
            acc += p.output_duration
        self.duration = acc

    def contains(self, t: float) -> bool:
        i = bisect_right(self._starts, t) - 1
        return i >= 0 and t < self.pieces[i].end

    def map(self, t: float) -> float:
        """Map an input time to the output; removed regions collapse onto the next cut."""
        i = bisect_right(self._starts, t) - 1
        if i < 0:
            return 0.0
        piece = self.pieces[i]
        if t < piece.end:
            return self._out_starts[i] + (t - piece.start) / piece.speed
        return self._out_starts[i] + piece.output_duration

    def map_interval(self, start: float, end: float, min_duration: float = 1e-3) -> Optional[Tuple[float, float]]:
        s, e = self.map(start), self.map(end)
        return (s, e) if e - s >= min_duration else None
