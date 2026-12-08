from __future__ import annotations

import numpy as np

from ..activity import SpeechProbs
from .base import Detector


class TenDetector(Detector):
    """TEN VAD (Agora, 2025): low-latency frame VAD with sharp speech/silence transitions."""

    name = "ten"
    description = "TEN VAD neural detector, 16 ms hops and fast speech-to-silence transitions."
    requires = ("ten_vad",)
    install_hint = "pip install 'trimsilence[ten]'"

    def __init__(self, hop_size: int = 256):
        self.ensure_available()
        self.hop_size = hop_size

    def detect(self, audio: np.ndarray, sample_rate: int) -> SpeechProbs:
        if sample_rate != 16000:
            raise ValueError("TEN VAD expects 16 kHz audio")
        from ten_vad import TenVad

        vad = TenVad(hop_size=self.hop_size, threshold=0.5)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        n = -(-len(pcm) // self.hop_size)
        frames = np.zeros(n * self.hop_size, dtype=np.int16)
        frames[: len(pcm)] = pcm
        frames = frames.reshape(n, self.hop_size)
        probs = np.empty(n, dtype=np.float32)
        for i in range(n):
            probs[i] = vad.process(frames[i])[0]
        return SpeechProbs(probs, self.hop_size / sample_rate)
