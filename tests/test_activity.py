import numpy as np
import pytest

from trimsilence.activity import (
    SpeechProbs,
    frame_energy_db,
    fuse,
    hysteresis,
    mask_to_segments,
    otsu_threshold,
    probs_to_segments,
    refine_boundaries,
)
from trimsilence.segments import Segment

from .conftest import SR, bursts


def test_hysteresis_keeps_state_between_thresholds():
    p = np.array([0.1, 0.6, 0.45, 0.4, 0.3, 0.45, 0.6, 0.2])
    mask = hysteresis(p, onset=0.5, offset=0.35)
    assert mask.tolist() == [False, True, True, True, False, False, True, False]


def test_hysteresis_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        hysteresis(np.zeros(3), onset=0.3, offset=0.5)


def test_mask_to_segments():
    mask = np.array([0, 1, 1, 0, 0, 1], dtype=bool)
    assert mask_to_segments(mask, hop=0.5) == [Segment(0.5, 1.5), Segment(2.5, 3.0)]


def test_resample_and_fuse():
    a = SpeechProbs(np.array([0.0, 1.0, 1.0, 0.0]), hop=0.5)
    b = SpeechProbs(np.zeros(8), hop=0.25)
    fused = fuse([a, b])
    assert fused.hop == 0.25
    assert len(fused.values) == 8
    assert fused.values.max() == pytest.approx(0.5)


def test_frame_energy_db_levels():
    x = bursts([(1.0, False), (1.0, True)])
    db = frame_energy_db(x, SR, hop=0.01)
    assert len(db) == 200
    assert db[20:80].mean() < -45
    assert db[120:180].mean() > -20


def test_otsu_separates_bimodal_sample():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(-60, 2, 500), rng.normal(-20, 3, 500)])
    assert -50 < otsu_threshold(values) < -30


def test_probs_to_segments_applies_min_durations_and_padding():
    hop = 0.01
    p = np.zeros(1000)
    p[100:300] = 0.9  # 1.0 - 3.0 s speech
    p[320:330] = 0.9  # 0.1 s blip after a 0.2 s gap -> merged (gap < min_silence)
    p[600:603] = 0.9  # 30 ms click -> removed (shorter than min_speech)
    p[700:900] = 0.9  # 7.0 - 9.0 s speech
    segs = probs_to_segments(SpeechProbs(p, hop), total=10.0, min_speech=0.1, min_silence=0.4, padding=0.1)
    assert len(segs) == 2
    assert segs[0].start == pytest.approx(0.9)
    assert segs[0].end == pytest.approx(3.4)
    assert segs[1].start == pytest.approx(6.9)
    assert segs[1].end == pytest.approx(9.1)


def test_probs_to_segments_absorbs_short_edges():
    p = np.zeros(300)
    p[20:280] = 1.0
    segs = probs_to_segments(SpeechProbs(p, 0.01), total=3.0, min_silence=0.4, padding=0.0)
    assert segs == [Segment(0.0, 3.0)]


def test_refine_never_moves_into_speech():
    hop = 0.01
    db = np.full(400, -30.0, dtype=np.float32)
    db[184:187] = -80  # a quiet dip just before the padded start
    raw = [Segment(2.0, 3.0)]
    padded = [Segment(1.9, 3.1)]
    out = refine_boundaries(raw, padded, db, hop, radius=0.06)
    assert out[0].start == pytest.approx(1.86, abs=0.011)
    assert out[0].start <= 2.0 and out[0].end >= 3.0
