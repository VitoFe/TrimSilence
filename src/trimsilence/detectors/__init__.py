"""Pluggable speech detectors.

A detector spec is a name (``energy``, ``silero``, ``ten``), ``auto`` (best
installed neural model, else energy), or several names joined with ``+`` to fuse
them, e.g. ``silero+ten`` or ``silero+energy``.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Type

import numpy as np

from ..activity import SpeechProbs, fuse
from .base import Detector, DetectorUnavailable
from .energy import EnergyDetector, auto_threshold_db
from .silero import SileroDetector
from .ten import TenDetector

log = logging.getLogger(__name__)

REGISTRY: Dict[str, Type[Detector]] = {
    EnergyDetector.name: EnergyDetector,
    SileroDetector.name: SileroDetector,
    TenDetector.name: TenDetector,
}

AUTO_PREFERENCE = ("silero", "ten", "energy")

__all__ = [
    "Detector",
    "DetectorUnavailable",
    "EnergyDetector",
    "SileroDetector",
    "TenDetector",
    "EnsembleDetector",
    "REGISTRY",
    "available_detectors",
    "create_detector",
    "auto_threshold_db",
]


class EnsembleDetector(Detector):
    """Late fusion: weighted mean of several detectors' probability tracks."""

    name = "ensemble"
    description = "Average of several detectors, e.g. silero+ten."

    def __init__(self, members: List[Detector], weights: Optional[List[float]] = None):
        self.members = members
        self.weights = weights

    def detect(self, audio: np.ndarray, sample_rate: int) -> SpeechProbs:
        return fuse([m.detect(audio, sample_rate) for m in self.members], self.weights)

    def describe(self) -> str:
        return " + ".join(m.describe() for m in self.members)


def available_detectors() -> Dict[str, Tuple[bool, Optional[str]]]:
    return {name: cls.availability() for name, cls in REGISTRY.items()}


def _create_one(name: str, energy_threshold_db: Optional[float]) -> Detector:
    cls = REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown detector '{name}'; choose from auto, {', '.join(REGISTRY)}")
    if cls is EnergyDetector:
        return EnergyDetector(threshold_db=energy_threshold_db)
    return cls()


def create_detector(spec: str = "auto", energy_threshold_db: Optional[float] = None) -> Detector:
    spec = (spec or "auto").strip().lower()
    if spec == "auto" and energy_threshold_db is not None:
        return EnergyDetector(threshold_db=energy_threshold_db)  # an explicit dB level implies energy
    if spec == "auto":
        for name in AUTO_PREFERENCE:
            ok, _ = REGISTRY[name].availability()
            if ok:
                if name == "energy":
                    log.warning(
                        "no neural VAD installed; falling back to the energy detector "
                        "(pip install 'trimsilence[silero]' for better results)"
                    )
                return _create_one(name, energy_threshold_db)
    names = [n.strip() for n in spec.replace(",", "+").split("+") if n.strip()]
    if not names:
        raise ValueError("empty detector spec")
    members = [_create_one(n, energy_threshold_db) for n in names]
    return members[0] if len(members) == 1 else EnsembleDetector(members)
