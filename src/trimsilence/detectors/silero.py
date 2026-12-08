from __future__ import annotations

import logging
import warnings

import numpy as np

from ..activity import SpeechProbs
from .base import Detector

log = logging.getLogger(__name__)

_FRAME = 512  # samples per Silero frame at 16 kHz (32 ms)


class SileroDetector(Detector):
    """Silero VAD: a small LSTM network trained on corpora covering 6000+ languages.

    Uses the batched "sequence" ONNX model from silero-vad >= 6.3 when onnxruntime is
    available (one ONNX call per ~16 s block instead of one per 32 ms frame) and falls
    back to the TorchScript model otherwise.
    """

    name = "silero"
    description = "Silero VAD v6 neural voice activity detector, robust to background noise."
    requires = ("silero_vad",)
    install_hint = "pip install 'trimsilence[silero]'"

    def __init__(self):
        self.ensure_available()
        self._model = None
        self._sequence = False

    def _load(self):
        if self._model is not None:
            return
        import silero_vad

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch.jit deprecation noise on new Pythons
            try:
                self._model = silero_vad.load_silero_vad(sequence=True)
                self._sequence = True
            except (TypeError, ImportError, FileNotFoundError, OSError) as exc:
                log.debug("Silero sequence model unavailable (%s); using TorchScript", exc)
                self._model = silero_vad.load_silero_vad()
                self._sequence = False

    def detect(self, audio: np.ndarray, sample_rate: int) -> SpeechProbs:
        if sample_rate != 16000:
            raise ValueError("Silero expects 16 kHz audio")
        self._load()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if self._sequence:
            probs = self._model.audio_forward(audio, sampling_rate=sample_rate)
        else:
            import torch

            with torch.inference_mode():
                self._model.reset_states()
                probs = self._model.audio_forward(torch.from_numpy(audio), sr=sample_rate)
                probs = probs.squeeze(0).cpu().numpy()
        return SpeechProbs(np.asarray(probs, dtype=np.float32), _FRAME / sample_rate)

    def describe(self) -> str:
        return "silero (sequence ONNX)" if self._sequence else "silero"
