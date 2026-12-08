"""Frame-level speech activity: probability tracks, fusion and binarization.

Every detector, whether it is a decibel meter or a neural network, produces a
:class:`SpeechProbs` track (one speech probability per hop). The rest of the
pipeline works on that one representation, so detectors can be swapped or fused
and all of them share the same post-processing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .segments import Segment, merge_close, normalize, pad, remove_short

__all__ = [
    "SpeechProbs",
    "hysteresis",
    "mask_to_segments",
    "fuse",
    "frame_energy_db",
    "otsu_threshold",
    "refine_boundaries",
    "probs_to_segments",
]


@dataclass
class SpeechProbs:
    """Speech probability per frame; frame ``i`` covers ``[i*hop, (i+1)*hop)``."""

    values: np.ndarray
    hop: float

    def __post_init__(self) -> None:
        self.values = np.clip(np.asarray(self.values, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if self.hop <= 0:
            raise ValueError("hop must be positive")

    @property
    def duration(self) -> float:
        return len(self.values) * self.hop

    def times(self) -> np.ndarray:
        """Frame centre times in seconds."""
        return (np.arange(len(self.values)) + 0.5) * self.hop

    def resample(self, hop: float, duration: Optional[float] = None) -> SpeechProbs:
        """Linearly interpolate onto a new frame grid."""
        duration = self.duration if duration is None else duration
        n = max(1, int(round(duration / hop)))
        new_times = (np.arange(n) + 0.5) * hop
        if len(self.values) == 0:
            return SpeechProbs(np.zeros(n, dtype=np.float32), hop)
        values = np.interp(new_times, self.times(), self.values)
        return SpeechProbs(values.astype(np.float32), hop)


def hysteresis(values: np.ndarray, onset: float, offset: float) -> np.ndarray:
    """Two-threshold (Schmitt trigger) binarization, vectorised.

    A frame becomes speech when its probability reaches ``onset`` and stays speech
    until it falls below ``offset``. Frames in between keep the previous state, which
    suppresses the rapid toggling a single threshold produces on noisy tracks.
    """
    if offset > onset:
        raise ValueError("offset threshold must not exceed onset threshold")
    values = np.asarray(values)
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=bool)
    state = np.full(n, -1, dtype=np.int8)
    state[values >= onset] = 1
    state[values < offset] = 0
    decided = np.where(state >= 0, np.arange(n), -1)
    last = np.maximum.accumulate(decided)
    return np.where(last >= 0, state[np.maximum(last, 0)] == 1, False)


def mask_to_segments(mask: np.ndarray, hop: float, total: Optional[float] = None) -> List[Segment]:
    """Convert a boolean frame mask into time segments."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return normalize((Segment(s * hop, e * hop) for s, e in zip(starts, ends, strict=True)), total)


def fuse(tracks: Sequence[SpeechProbs], weights: Optional[Sequence[float]] = None) -> SpeechProbs:
    """Late fusion of several detectors: weighted mean on the finest common grid."""
    if not tracks:
        raise ValueError("nothing to fuse")
    if len(tracks) == 1:
        return tracks[0]
    weights = np.ones(len(tracks)) if weights is None else np.asarray(weights, dtype=float)
    if len(weights) != len(tracks):
        raise ValueError("one weight per track is required")
    hop = min(t.hop for t in tracks)
    duration = max(t.duration for t in tracks)
    stack = np.stack([t.resample(hop, duration).values for t in tracks])
    return SpeechProbs((weights[:, None] * stack).sum(axis=0) / weights.sum(), hop)


def frame_energy_db(audio: np.ndarray, sr: int, hop: float = 0.01, window: float = 0.03) -> np.ndarray:
    """Short-time RMS level in dBFS, one value per ``hop`` (memory-light for long files)."""
    hop_len = max(1, int(round(hop * sr)))
    n = len(audio) // hop_len
    if n == 0:
        return np.full(1, -120.0, dtype=np.float32)
    blocks = np.asarray(audio[: n * hop_len], dtype=np.float32).reshape(n, hop_len)
    energy = np.einsum("ij,ij->i", blocks, blocks, dtype=np.float64)
    k = max(1, int(round(window / hop)))
    if k > 1:
        energy = np.convolve(energy, np.ones(k), mode="same")
        counts = np.convolve(np.ones(n), np.ones(k), mode="same")
    else:
        counts = np.ones(n)
    rms = np.sqrt(energy / (counts * hop_len))
    return (20.0 * np.log10(rms + 1e-10)).astype(np.float32)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's method: the cut that maximises between-class variance of a 1-D sample."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-6:
        return float(lo)
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m / w0
        mu1 = (m[-1] - m) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between = np.nan_to_num(between, nan=-1.0)
    # With well-separated classes the criterion is flat across the empty gap between
    # them; take the middle of that plateau rather than its lowest edge.
    best = np.flatnonzero(between >= between.max() * (1.0 - 1e-9))
    return float(0.5 * (edges[best[0] + 1] + edges[best[-1] + 1]))


def refine_boundaries(
    raw: Sequence[Segment],
    padded: Sequence[Segment],
    energy_db: np.ndarray,
    hop: float,
    radius: float,
) -> List[Segment]:
    """Move each cut point to the quietest frame nearby, never into detected speech.

    ``raw`` are the unpadded speech segments and ``padded`` the segments after
    padding. A padded start may move by up to ``radius`` seconds, but never past the
    first raw speech frame it covers (likewise for ends), so speech is not clipped.
    """
    if radius <= 0 or len(energy_db) == 0:
        return list(padded)
    raw = list(raw)
    n = len(energy_db)
    r = int(round(radius / hop))

    def quietest(lo_t: float, hi_t: float, target: float) -> float:
        lo, hi = max(0, int(np.floor(lo_t / hop))), min(n, int(np.ceil(hi_t / hop)))
        if hi - lo < 2:
            return target
        window = energy_db[lo:hi]
        # Prefer the closest frame among near-minimal ones (within 1 dB).
        candidates = np.flatnonzero(window <= window.min() + 1.0) + lo
        best = candidates[np.argmin(np.abs((candidates + 0.5) * hop - target))]
        return float(best * hop)

    out = []
    for seg in padded:
        inside = [s for s in raw if s.start >= seg.start - 1e-6 and s.end <= seg.end + 1e-6]
        first_speech = inside[0].start if inside else seg.start
        last_speech = inside[-1].end if inside else seg.end
        start = quietest(seg.start - r * hop, min(seg.start + r * hop, first_speech), seg.start)
        end = quietest(max(seg.end - r * hop, last_speech), seg.end + r * hop, seg.end)
        start = min(start, first_speech)
        end = max(end, last_speech)
        out.append(Segment(start, end))
    return normalize(out)


def probs_to_segments(
    probs: SpeechProbs,
    total: float,
    onset: float = 0.5,
    offset: Optional[float] = None,
    min_speech: float = 0.1,
    min_silence: float = 0.4,
    padding: float = 0.12,
    energy_db: Optional[np.ndarray] = None,
    energy_hop: float = 0.01,
    refine_radius: float = 0.0,
) -> List[Segment]:
    """Turn a probability track into the speech segments to keep.

    Steps: hysteresis binarization -> drop blips shorter than ``min_speech`` ->
    pad by ``padding`` -> optionally snap cut points to energy minima -> fill gaps
    shorter than ``min_silence``. After the last step every removed silence is at
    least ``min_silence`` seconds long.
    """
    offset = max(0.0, onset - 0.15) if offset is None else offset
    mask = hysteresis(probs.values, onset, offset)
    raw = remove_short(mask_to_segments(mask, probs.hop, total), min_speech)
    padded = pad(raw, padding, padding, total)
    if energy_db is not None and refine_radius > 0:
        padded = refine_boundaries(raw, padded, energy_db, energy_hop, refine_radius)
    segments = merge_close(padded, min_silence)
    # Short silences at the very beginning or end are not worth a cut either.
    if segments and segments[0].start < min_silence:
        segments[0] = Segment(0.0, segments[0].end)
    if segments and total - segments[-1].end < min_silence:
        segments[-1] = Segment(segments[-1].start, total)
    return normalize(segments, total)
