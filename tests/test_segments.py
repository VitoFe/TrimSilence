import pytest

from trimsilence.segments import (
    Piece,
    Segment,
    Timeline,
    invert,
    merge_close,
    normalize,
    pad,
    remove_short,
    snap,
    subtract,
    total_duration,
)


def S(a, b):
    return Segment(a, b)


def test_normalize_sorts_clips_and_merges():
    segs = [S(5, 6), S(-1, 1), S(0.5, 2), S(9, 12), S(3, 3)]
    assert normalize(segs, total=10) == [S(0, 2), S(5, 6), S(9, 10)]


def test_merge_close_and_remove_short():
    segs = [S(0, 1), S(1.2, 2), S(3, 4)]
    assert merge_close(segs, 0.3) == [S(0, 2), S(3, 4)]
    assert remove_short([S(0, 0.05), S(1, 2)], 0.1) == [S(1, 2)]


def test_pad_clips_to_timeline_and_merges():
    assert pad([S(0.1, 1), S(1.3, 2)], 0.2, 0.2, total=2.1) == [S(0, 2.1)]


def test_invert_roundtrip():
    segs = [S(1, 2), S(3, 4)]
    assert invert(segs, 5) == [S(0, 1), S(2, 3), S(4, 5)]
    assert invert(invert(segs, 5), 5) == segs
    assert invert([], 2) == [S(0, 2)]


def test_subtract():
    assert subtract([S(0, 10)], [S(2, 3), S(5, 6)]) == [S(0, 2), S(3, 5), S(6, 10)]
    assert subtract([S(0, 1)], [S(-1, 2)]) == []
    assert subtract([S(0, 1), S(2, 3)], [S(0.5, 2.5)]) == [S(0, 0.5), S(2.5, 3)]


def test_snap_to_frame_grid():
    step = 1 / 25
    out = snap([S(0.013, 1.019)], step)
    assert out[0].start == pytest.approx(0.0)
    assert out[0].end == pytest.approx(1.0)  # 1.019 s is closer to frame 25 than 26


def test_total_duration():
    assert total_duration([S(0, 1), S(2, 2.5)]) == pytest.approx(1.5)


def test_timeline_maps_cut_and_speed_pieces():
    tl = Timeline([Piece(0, 2), Piece(4, 8, speed=4.0), Piece(10, 11)])
    assert tl.duration == pytest.approx(2 + 1 + 1)
    assert tl.map(1.0) == pytest.approx(1.0)
    assert tl.map(3.0) == pytest.approx(2.0)  # removed region collapses onto the cut
    assert tl.map(6.0) == pytest.approx(2.5)  # half-way through a 4x piece
    assert tl.map(10.5) == pytest.approx(3.5)
    assert tl.contains(1.0) and not tl.contains(9.0)
    assert tl.map_interval(2.5, 3.5) is None  # entirely removed
    assert tl.map_interval(1.5, 4.0) == pytest.approx((1.5, 2.0))
