import importlib.util

import numpy as np
import pytest

from trimsilence.activity import frame_energy_db
from trimsilence.detectors import (
    EnergyDetector,
    EnsembleDetector,
    auto_threshold_db,
    available_detectors,
    create_detector,
)

from .conftest import SR, bursts


def test_auto_threshold_between_noise_floor_and_signal():
    x = bursts([(1, False), (1, True), (1.5, False), (1, True), (1, False)])
    level = frame_energy_db(x, SR)
    thr = auto_threshold_db(level)
    assert -48 < thr < -18


def test_auto_threshold_with_digital_silence():
    x = bursts([(1, False), (1, True), (1, False), (1, True)], noise=0.0)
    thr = auto_threshold_db(frame_energy_db(x, SR))
    assert -95 < thr < -25


def test_auto_threshold_with_muted_intro_and_noise_floor():
    x = np.concatenate([np.zeros(SR * 3, dtype=np.float32), bursts([(1, False), (1, True), (1, False), (1, True)])])
    thr = auto_threshold_db(frame_energy_db(x, SR))
    assert -48 < thr < -18  # the split is between noise floor and signal, not at the muted part


def test_energy_detector_finds_bursts():
    x = bursts([(1, False), (1, True), (1, False)])
    det = EnergyDetector()
    probs = det.detect(x, SR)
    assert det.last_threshold_db is not None
    t = probs.times()
    assert probs.values[(t > 1.2) & (t < 1.8)].min() > 0.9
    assert probs.values[(t > 0.2) & (t < 0.8)].max() < 0.1


def test_energy_detector_fixed_threshold():
    x = bursts([(1, True)], amp=0.01)  # about -46 dBFS
    assert EnergyDetector(threshold_db=-55).detect(x, SR).values.mean() > 0.9
    assert EnergyDetector(threshold_db=-30).detect(x, SR).values.mean() < 0.1


def test_create_detector_specs():
    assert isinstance(create_detector("energy"), EnergyDetector)
    assert create_detector("energy", energy_threshold_db=-35).threshold_db == -35
    ens = create_detector("energy+energy")
    assert isinstance(ens, EnsembleDetector) and len(ens.members) == 2
    with pytest.raises(ValueError):
        create_detector("nope")
    assert create_detector("auto") is not None
    assert set(available_detectors()) == {"energy", "silero", "ten"}


@pytest.mark.skipif(importlib.util.find_spec("silero_vad") is None, reason="silero-vad not installed")
def test_silero_contract():
    det = create_detector("silero")
    x = bursts([(2.0, False)], noise=0.01)
    probs = det.detect(x, SR)
    assert probs.hop == pytest.approx(0.032)
    assert abs(len(probs.values) - 2.0 / 0.032) <= 1
    assert probs.values.max() < 0.5  # noise is not speech


@pytest.mark.skipif(importlib.util.find_spec("ten_vad") is None, reason="ten-vad not installed")
def test_ten_contract():
    det = create_detector("ten")
    probs = det.detect(bursts([(2.0, False)], noise=0.01), SR)
    assert probs.hop == pytest.approx(0.016)
    assert abs(len(probs.values) - 125) <= 1
    assert np.median(probs.values) < 0.5  # the first few frames are a warm-up transient
