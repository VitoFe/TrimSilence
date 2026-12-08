from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from typing import ClassVar, Optional, Sequence, Tuple

import numpy as np

from ..activity import SpeechProbs


class DetectorUnavailable(RuntimeError):
    """The optional dependency a detector needs is not installed."""


class Detector(ABC):
    """Turns 16 kHz mono audio into a frame-level speech probability track."""

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    requires: ClassVar[Sequence[str]] = ()  # importable module names
    install_hint: ClassVar[str] = ""

    @classmethod
    def availability(cls) -> Tuple[bool, Optional[str]]:
        missing = [m for m in cls.requires if importlib.util.find_spec(m) is None]
        if missing:
            return False, f"missing {', '.join(missing)} ({cls.install_hint})"
        return True, None

    @classmethod
    def ensure_available(cls) -> None:
        ok, why = cls.availability()
        if not ok:
            raise DetectorUnavailable(f"detector '{cls.name}' is unavailable: {why}")

    @abstractmethod
    def detect(self, audio: np.ndarray, sample_rate: int) -> SpeechProbs:
        """Return one speech probability per frame."""

    def describe(self) -> str:
        return self.name
