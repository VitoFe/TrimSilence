"""High-level API: analyse a file, build the edit, render it."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .activity import SpeechProbs, frame_energy_db, probs_to_segments
from .detectors import EnergyDetector, EnsembleDetector, create_detector
from .media import ANALYSIS_SAMPLE_RATE, MediaInfo, load_audio, probe
from .render import EncodeOptions, render
from .segments import Piece, Segment, Timeline, invert, normalize, snap, subtract, total_duration
from .transcribe import FillerMatcher, Transcript, filler_cuts, transcribe

log = logging.getLogger(__name__)

__all__ = ["TrimConfig", "Analysis", "analyze", "build_pieces", "render_analysis", "trim"]


@dataclass
class TrimConfig:
    """Every knob of the pipeline. Defaults suit talking-head videos and podcasts."""

    # detection
    detector: str = "auto"
    threshold: float = 0.5  # speech probability needed to start a speech region
    neg_threshold: Optional[float] = None  # probability below which it ends (default threshold - 0.15)
    energy_threshold_db: Optional[float] = None  # energy detector only; None = automatic (Otsu)
    # editing
    min_silence: float = 0.4  # only silences at least this long are removed
    min_speech: float = 0.1  # shorter detections are treated as noise
    padding: float = 0.12  # seconds of context kept around speech
    refine_radius: float = 0.05  # snap cut points to the quietest frame within this radius
    mode: str = "cut"  # "cut" removes silences, "speed" fast-forwards them
    silence_speed: float = 8.0
    # transcription (Whisper)
    remove_fillers: bool = False
    filler_words: Sequence[str] = ()
    transcribe: bool = False  # forced on by remove_fillers or subtitle export
    whisper_model: str = "small"
    language: Optional[str] = None
    device: str = "auto"
    compute_type: str = "auto"

    def validate(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if self.neg_threshold is not None and not 0.0 <= self.neg_threshold <= self.threshold:
            raise ValueError("neg_threshold must be between 0 and threshold")
        if self.mode not in ("cut", "speed"):
            raise ValueError("mode must be 'cut' or 'speed'")
        if self.silence_speed < 1.0:
            raise ValueError("silence_speed must be >= 1")
        for name in ("min_silence", "min_speech", "padding", "refine_radius"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass
class Analysis:
    """Everything decided about one input; can be rendered or exported."""

    input: Path
    info: MediaInfo
    config: TrimConfig
    detector: str
    probs: SpeechProbs
    energy_db: np.ndarray
    speech: List[Segment]
    pieces: List[Piece]
    transcript: Optional[Transcript] = None
    filler_segments: List[Segment] = field(default_factory=list)
    energy_threshold_db: Optional[float] = None
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.info.duration

    @property
    def timeline(self) -> Timeline:
        return Timeline(self.pieces)

    @property
    def output_duration(self) -> float:
        return sum(p.output_duration for p in self.pieces)

    @property
    def removed(self) -> List[Segment]:
        """Input regions that do not appear in the output (cut mode) or are sped up."""
        kept = [Segment(p.start, p.end) for p in self.pieces if p.speed == 1.0]
        return invert(kept, self.duration)

    def stats(self) -> Dict[str, float]:
        out = self.output_duration
        return {
            "input_duration": round(self.duration, 3),
            "output_duration": round(out, 3),
            "saved_seconds": round(self.duration - out, 3),
            "saved_percent": round(100.0 * (1 - out / self.duration), 1) if self.duration else 0.0,
            "speech_seconds": round(total_duration(self.speech), 3),
            "pieces": len(self.pieces),
            "fillers_removed": len(self.filler_segments),
        }

    def to_dict(self) -> dict:
        cfg = asdict(self.config)
        cfg["filler_words"] = list(cfg["filler_words"])
        return {
            "trimsilence_version": __version__,
            "input": str(self.input),
            "media": {
                "duration": round(self.info.duration, 3),
                "has_video": self.info.has_video,
                "frame_rate": str(self.info.frame_rate) if self.info.frame_rate else None,
                "width": self.info.width,
                "height": self.info.height,
                "sample_rate": self.info.sample_rate,
                "channels": self.info.channels,
            },
            "detector": self.detector,
            "energy_threshold_db": self.energy_threshold_db,
            "config": cfg,
            "stats": self.stats(),
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            "speech": [s.to_list() for s in self.speech],
            "removed": [s.to_list() for s in self.removed],
            "pieces": [{"start": round(p.start, 4), "end": round(p.end, 4), "speed": p.speed} for p in self.pieces],
            "fillers": [s.to_list() for s in self.filler_segments],
            "transcript": (
                {
                    "language": self.transcript.language,
                    "model": self.transcript.model,
                    "words": [w.to_dict() for w in self.transcript.words],
                }
                if self.transcript
                else None
            ),
        }


def build_pieces(
    duration: float,
    speech: Sequence[Segment],
    cuts: Sequence[Segment] = (),
    mode: str = "cut",
    silence_speed: float = 8.0,
    frame_step: Optional[float] = None,
) -> List[Piece]:
    """Turn speech segments (+ filler cuts) into the ordered list of output pieces."""
    step = frame_step or 0.0
    speech = snap(subtract(normalize(speech, duration), cuts), step, duration)
    cuts = snap(cuts, step, duration)
    min_len = max(step, 0.02)
    pieces = [Piece(s.start, s.end, 1.0) for s in speech if s.duration >= min_len]
    if mode == "speed":
        silences = subtract(invert(speech, duration), cuts)
        for s in silences:
            if s.duration / silence_speed >= min_len:
                pieces.append(Piece(s.start, s.end, silence_speed))
    pieces.sort(key=lambda p: p.start)
    return pieces


def analyze(input_path, config: Optional[TrimConfig] = None) -> Analysis:
    """Probe and decode the input, detect speech, (optionally) transcribe, plan the edit."""
    config = config or TrimConfig()
    config.validate()
    input_path = Path(input_path)
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    info = probe(input_path)
    if not info.has_audio:
        raise ValueError(f"{input_path} has no audio stream; nothing to analyse")
    audio = load_audio(input_path, ANALYSIS_SAMPLE_RATE)
    audio_duration = len(audio) / ANALYSIS_SAMPLE_RATE
    if info.duration <= 0:
        info.duration = audio_duration
    timings["decode"] = time.perf_counter() - t0
    log.info("decoded %.1f s of audio from %s", audio_duration, input_path.name)

    t0 = time.perf_counter()
    detector = create_detector(config.detector, config.energy_threshold_db)
    probs = detector.detect(audio, ANALYSIS_SAMPLE_RATE)
    timings["detect"] = time.perf_counter() - t0
    energy_hop = 0.01
    energy_db = frame_energy_db(audio, ANALYSIS_SAMPLE_RATE, hop=energy_hop)
    energy_threshold = _energy_threshold(detector)
    log.info("speech detection with %s took %.2f s", detector.describe(), timings["detect"])

    speech = probs_to_segments(
        probs,
        total=info.duration,
        onset=config.threshold,
        offset=config.neg_threshold,
        min_speech=config.min_speech,
        min_silence=config.min_silence,
        padding=config.padding,
        energy_db=energy_db,
        energy_hop=energy_hop,
        refine_radius=config.refine_radius,
    )

    transcript = None
    fillers: List[Segment] = []
    if config.transcribe or config.remove_fillers:
        t0 = time.perf_counter()
        transcript = transcribe(
            audio,
            model=config.whisper_model,
            language=config.language,
            device=config.device,
            compute_type=config.compute_type,
            matcher=FillerMatcher(config.filler_words),
        )
        timings["transcribe"] = time.perf_counter() - t0
        if config.remove_fillers:
            fillers = normalize(filler_cuts(transcript.words), info.duration)

    frame_step = 1.0 / info.fps if info.has_video and info.fps else None
    pieces = build_pieces(info.duration, speech, fillers, config.mode, config.silence_speed, frame_step)

    return Analysis(
        input=input_path,
        info=info,
        config=config,
        detector=detector.describe(),
        probs=probs,
        energy_db=energy_db,
        speech=speech,
        pieces=pieces,
        transcript=transcript,
        filler_segments=fillers,
        energy_threshold_db=energy_threshold,
        timings=timings,
    )


def _energy_threshold(detector) -> Optional[float]:
    if isinstance(detector, EnergyDetector):
        return detector.last_threshold_db
    if isinstance(detector, EnsembleDetector):
        for m in detector.members:
            if isinstance(m, EnergyDetector):
                return m.last_threshold_db
    return None


def render_analysis(
    analysis: Analysis,
    output_path,
    options: Optional[EncodeOptions] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> Path:
    t0 = time.perf_counter()
    path = render(analysis.input, output_path, analysis.pieces, analysis.info, options, progress)
    analysis.timings["render"] = time.perf_counter() - t0
    return path


def default_output_path(input_path) -> Path:
    p = Path(input_path)
    return p.with_name(f"{p.stem}_trimmed{p.suffix}")


def trim(input_path, output_path=None, config: Optional[TrimConfig] = None, **overrides) -> Analysis:
    """One-call API: ``trim("talk.mp4", detector="silero", remove_fillers=True)``.

    Keyword overrides are :class:`TrimConfig` fields; ``encode=EncodeOptions(...)``
    controls the encoder.
    """
    encode = overrides.pop("encode", None)
    config = config or TrimConfig()
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise TypeError(f"unknown option '{key}'")
        setattr(config, key, value)
    analysis = analyze(input_path, config)
    render_analysis(analysis, output_path or default_output_path(input_path), encode)
    return analysis
