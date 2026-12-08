import pytest

from trimsilence.segments import Piece, Timeline
from trimsilence.transcribe import FillerMatcher, Word, build_cues, filler_cuts

FILLERS = ["um", " Umm,", "uh", "UHHH", "[UH]", "[UM]", "erm", "ehm", "hmm", "mhm", "Äh", "ähm", "euh"]


@pytest.mark.parametrize("token", FILLERS)
def test_fillers_detected(token):
    assert FillerMatcher()(token)


@pytest.mark.parametrize("token", ["umbrella", "a", "the", "er", "em", "ah", "like", "humm us", "", "..."])
def test_non_fillers_kept(token):
    assert not FillerMatcher()(token)


def test_extra_filler_words():
    m = FillerMatcher(["like", "Basically"])
    assert m(" like,") and m("basically") and not m("likely")


def W(start, end, text, filler=False):
    return Word(start, end, text, 1.0, filler)


def test_filler_cut_extends_into_pauses_but_leaves_a_gap():
    words = [W(0.0, 0.5, " So"), W(1.0, 1.3, " um", True), W(2.0, 2.4, " we")]
    (cut,) = filler_cuts(words, max_extend=0.3, keep_gap=0.2)
    assert cut.start == pytest.approx(0.7)
    assert cut.end == pytest.approx(1.6)


def test_filler_cut_never_shrinks_below_the_word():
    words = [W(0.0, 1.05, " So"), W(1.0, 1.3, " uh", True), W(1.3, 1.6, " yes")]
    (cut,) = filler_cuts(words)
    assert cut.start <= 1.0 and cut.end >= 1.3


def test_build_cues_retimes_and_drops_fillers():
    words = [
        W(0.0, 0.4, " Hello"),
        W(0.4, 0.9, " world."),
        W(3.0, 3.3, " um", True),
        W(5.0, 5.5, " Next"),
        W(5.5, 6.0, " part."),
    ]
    tl = Timeline([Piece(0, 1), Piece(5, 6)])
    cues = build_cues(words, tl)
    assert [c.text for c in cues] == ["Hello world.", "Next part."]
    assert cues[1].start == pytest.approx(1.0)
    assert cues[1].end == pytest.approx(2.0)


def test_build_cues_respects_max_chars():
    words = [W(i * 0.3, i * 0.3 + 0.25, " word") for i in range(20)]
    cues = build_cues(words, max_chars=20)
    assert len(cues) > 3
    assert all(len(c.text) <= 25 for c in cues)
