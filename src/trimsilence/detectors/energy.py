from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..activity import SpeechProbs, frame_energy_db, otsu_threshold
from .base import Detector

log = logging.getLogger(__name__)


def auto_threshold_db(level_db: np.ndarray) -> float:
    """Pick a silence threshold from the level distribution (no tuning needed).

    Otsu's method splits the frame levels into a "noise floor" and a "signal"
    cluster. The result is clamped so the threshold stays a few dB above the noise
    floor and well below the loud parts, which keeps it sensible on recordings that
    contain almost no silence or almost no speech.
    """
    level = np.clip(np.asarray(level_db, dtype=np.float64), -100.0, 0.0)
    if level.size < 10:
        return -50.0

    def pick(values: np.ndarray) -> Optional[float]:
        floor, peak = np.percentile(values, [5, 95])
        if peak - floor < 21.0:  # no clear quiet/loud split in this sample
            return None
        return float(np.clip(otsu_threshold(values), floor + 3.0, peak - 18.0))

    # Digital silence (exact zeros, muted intros) would form its own cluster and
    # pull the split below a real noise floor, so try without it first.
    active = level[level > -95.0]
    if active.size >= 10:
        threshold = pick(active)
        if threshold is not None:
            return threshold
    threshold = pick(level)
    if threshold is not None:
        return threshold
    # Low dynamic range everywhere: all speech or all noise. Stay just above the floor.
    return float(np.percentile(level, 5) + 3.0)


class EnergyDetector(Detector):
    """Classic short-time loudness with a fixed or automatic (Otsu) threshold."""

    name = "energy"
    description = "RMS loudness in dBFS; fixed threshold or automatic Otsu calibration. No ML deps."

    def __init__(self, threshold_db: Optional[float] = None, hop: float = 0.01, softness_db: float = 3.0):
        self.threshold_db = threshold_db
        self.hop = hop
        self.softness_db = softness_db
        self.last_threshold_db: Optional[float] = None

    def detect(self, audio: np.ndarray, sample_rate: int) -> SpeechProbs:
        level = frame_energy_db(audio, sample_rate, hop=self.hop)
        threshold = self.threshold_db if self.threshold_db is not None else auto_threshold_db(level)
        self.last_threshold_db = float(threshold)
        log.info("energy threshold: %.1f dBFS%s", threshold, "" if self.threshold_db is not None else " (auto)")
        # A soft (logistic) mapping turns loudness into a pseudo-probability so the
        # same hysteresis post-processing applies to every detector: p = 0.5 at the
        # threshold, ~0.35 about one dB below it.
        z = np.clip((level - threshold) / self.softness_db, -30, 30)
        probs = 1.0 / (1.0 + np.exp(-z))
        return SpeechProbs(probs, self.hop)

    def describe(self) -> str:
        if self.threshold_db is None:
            return "energy (auto threshold)"
        return f"energy ({self.threshold_db:g} dBFS)"
