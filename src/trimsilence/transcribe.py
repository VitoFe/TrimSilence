"""Speech recognition with word timestamps: filler-word detection and subtitles.

Uses faster-whisper (CTranslate2). Stock Whisper tends to *omit* disfluencies such
as "um" and "uh", so two countermeasures are available:

* a disfluent initial prompt (the trick recommended in OpenAI's Whisper prompting
  guide) that nudges the decoder towards verbatim transcripts, and
* verbatim fine-tunes such as CrisperWhisper
  (``--whisper-model nyralabs/faster_CrisperWhisper``), trained to transcribe
  every filler with tighter word timestamps (Wagner et al., arXiv:2408.16589).
  Note that the CrisperWhisper weights are licensed for non-commercial use.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .segments import Segment, Timeline

log = logging.getLogger(__name__)

__all__ = [
    "Word",
    "Transcript",
    "FillerMatcher",
    "transcribe",
    "whisper_available",
    "Cue",
    "build_cues",
    "filler_cuts",
]

# Pure vocalised hesitations in several languages. Patterns are matched against the
# whole normalised token, so "umm"/"ummm" match but "umbrella" does not. Ambiguous
# real words (German "er", Portuguese "em", "ah", "like") are deliberately left out;
# add them with --filler-words when they are fillers in your recordings.
DEFAULT_FILLER_PATTERNS = (
    r"u+h*m+",  # um, umm, uhm
    r"u+h+",  # uh, uhh
    r"e+r+m+",  # erm
    r"e+h+m+",  # ehm (it)
    r"h+m+",  # hm, hmm
    r"m+h*m+",  # mm, mhm
    r"ä+h+m*",  # äh, ähm (de)
    r"ö+h*m+",  # öhm (de)
    r"e+u+h+",  # euh (fr)
)

# Disfluent prompts nudge Whisper into transcribing hesitations instead of
# cleaning them up. Only used when the language is known.
FILLER_PROMPTS = {
    "en": "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking.",
    "it": "Ehm, allora... cioè, ehm, vediamo un attimo. Mmh, sì.",
    "de": "Ähm, also, äh... ich meine, ähm, ja. Hmm, okay.",
    "fr": "Euh, alors, bah... euh, je veux dire, hmm, voilà.",
    "es": "Eh, bueno... em, o sea, vamos a ver. Mmm, vale.",
}

_TOKEN_CLEAN = re.compile(r"[^\w']+", re.UNICODE)


def normalize_token(text: str) -> str:
    return _TOKEN_CLEAN.sub("", text.lower()).strip("'")


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float = 1.0
    filler: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 3), round(self.end, 3)
        d["probability"] = round(self.probability, 3)
        return d


@dataclass
class Transcript:
    words: List[Word]
    language: Optional[str] = None
    model: Optional[str] = None

    @property
    def fillers(self) -> List[Word]:
        return [w for w in self.words if w.filler]

    @property
    def text(self) -> str:
        return "".join(w.text if w.text.startswith(" ") else " " + w.text for w in self.words).strip()


class FillerMatcher:
    """Decides whether a recognised token is a filler word."""

    def __init__(self, extra_words: Iterable[str] = (), patterns: Sequence[str] = DEFAULT_FILLER_PATTERNS):
        self._regex = re.compile("^(?:" + "|".join(patterns) + ")$") if patterns else None
        self._words = {normalize_token(w) for w in extra_words if normalize_token(w)}

    def __call__(self, text: str) -> bool:
        token = normalize_token(text)
        if not token:
            return False
        return token in self._words or bool(self._regex and self._regex.match(token))


def whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def transcribe(
    audio: np.ndarray,
    model: str = "small",
    language: Optional[str] = None,
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 5,
    verbatim_prompt: bool = True,
    matcher: Optional[FillerMatcher] = None,
) -> Transcript:
    """Transcribe 16 kHz mono audio with word-level timestamps."""
    if not whisper_available():
        raise RuntimeError("transcription needs faster-whisper: pip install 'trimsilence[whisper]'")
    from faster_whisper import WhisperModel

    matcher = matcher or FillerMatcher()
    log.info("loading Whisper model '%s' (device=%s, compute_type=%s)", model, device, compute_type)
    whisper = WhisperModel(model, device=device, compute_type=compute_type)
    prompt = FILLER_PROMPTS.get((language or "").lower()) if verbatim_prompt else None
    segments, info = whisper.transcribe(
        np.ascontiguousarray(audio, dtype=np.float32),
        language=language,
        beam_size=beam_size,
        word_timestamps=True,
        initial_prompt=prompt,
        vad_filter=True,
        condition_on_previous_text=False,  # avoids repetition loops on long files
    )
    words: List[Word] = []
    for segment in segments:
        for w in segment.words or ():
            if w.end <= w.start:
                continue
            words.append(Word(float(w.start), float(w.end), w.word, float(w.probability), matcher(w.word)))
    log.info(
        "transcribed %d words (%d fillers), language=%s",
        len(words),
        sum(w.filler for w in words),
        info.language,
    )
    return Transcript(words=words, language=info.language, model=model)


def filler_cuts(words: Sequence[Word], max_extend: float = 0.3, keep_gap: float = 0.2) -> List[Segment]:
    """Intervals to remove for each filler, widened into the pauses around it.

    A filler is usually surrounded by short pauses, and cutting only the word would
    leave an unnaturally long gap ("so ... ... we"). Each cut grows by at most
    ``max_extend`` seconds per side towards the neighbouring words, but leaves about
    ``keep_gap`` seconds of pause so the words do not collide.
    """
    cuts: List[Segment] = []
    half = keep_gap / 2.0
    for i, w in enumerate(words):
        if not w.filler:
            continue
        prev_end = max((p.end for p in words[:i] if not p.filler), default=-1e9)
        next_start = min((n.start for n in words[i + 1 :] if not n.filler), default=1e9)
        start = min(w.start, max(prev_end + half, w.start - max_extend))
        end = max(w.end, min(next_start - half, w.end + max_extend))
        cuts.append(Segment(max(0.0, start), end))
    return cuts


@dataclass
class Cue:
    start: float
    end: float
    text: str


def build_cues(
    words: Sequence[Word],
    timeline: Optional[Timeline] = None,
    max_chars: int = 42,
    max_duration: float = 6.0,
    max_gap: float = 1.0,
    include_fillers: bool = False,
) -> List[Cue]:
    """Group words into subtitle cues, re-timed onto the output timeline."""
    cues: List[Cue] = []
    current: List[Word] = []

    def flush() -> None:
        if not current:
            return
        text = "".join(w.text if w.text.startswith(" ") else " " + w.text for w in current).strip()
        start, end = current[0].start, current[-1].end
        if timeline is not None:
            mapped = timeline.map_interval(start, end)
            if mapped is None:
                current.clear()
                return
            start, end = mapped
        if text:
            cues.append(Cue(start, end, text))
        current.clear()

    for w in words:
        if (w.filler and not include_fillers) or (timeline is not None and not _kept(w, timeline)):
            continue
        if current:
            joined = len("".join(x.text for x in current)) + len(w.text)
            if (
                joined > max_chars
                or w.end - current[0].start > max_duration
                or w.start - current[-1].end > max_gap
                or (timeline is not None and _crosses_cut(current[-1], w, timeline))
            ):
                flush()
        current.append(w)
        if w.text.rstrip().endswith((".", "?", "!", "。", "？", "！")):
            flush()
    flush()
    return cues


def _kept(word: Word, timeline: Timeline) -> bool:
    mid = 0.5 * (word.start + word.end)
    return timeline.contains(mid)


def _crosses_cut(a: Word, b: Word, timeline: Timeline) -> bool:
    """True if material was removed between two words: start a new cue there."""
    gap_in = b.start - a.end
    gap_out = timeline.map(b.start) - timeline.map(a.end)
    return gap_in - gap_out > 0.3
