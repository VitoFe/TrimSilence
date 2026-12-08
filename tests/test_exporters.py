from fractions import Fraction

from trimsilence.exporters import srt_time, to_timecode, write_audacity_labels, write_edl, write_srt, write_vtt
from trimsilence.segments import Piece, Segment
from trimsilence.transcribe import Cue


def test_timecodes():
    assert to_timecode(0, 25) == "00:00:00:00"
    assert to_timecode(3661.48, 25) == "01:01:01:12"
    assert srt_time(3661.5) == "01:01:01,500"
    assert srt_time(1.2346, ".") == "00:00:01.235"


def test_edl(tmp_path):
    pieces = [Piece(1.0, 2.0), Piece(5.0, 9.0, speed=4.0)]
    text = write_edl(pieces, tmp_path / "a.edl", "clip.mp4", Fraction(25)).read_text()
    lines = text.splitlines()
    assert lines[0] == "TITLE: clip"
    assert lines[1] == "FCM: NON-DROP FRAME"
    assert lines[3].startswith("001  AX       B     C        00:00:01:00 00:00:02:00 00:00:00:00 00:00:01:00")
    assert "002  AX       B     C        00:00:05:00 00:00:09:00 00:00:01:00 00:00:02:00" in text
    assert "M2   AX       100.0" in text
    assert text.count("* FROM CLIP NAME: clip.mp4") == 2


def test_labels(tmp_path):
    path = write_audacity_labels([Segment(0, 1)], tmp_path / "l.txt", fillers=[Segment(2, 2.5)])
    assert path.read_text().splitlines() == ["0.000000\t1.000000\tsilence", "2.000000\t2.500000\tfiller"]


def test_srt_and_vtt(tmp_path):
    cues = [Cue(0, 1.5, "Hello"), Cue(2, 3, "World")]
    srt = write_srt(cues, tmp_path / "a.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\nHello\n\n2\n")
    vtt = write_vtt(cues, tmp_path / "a.vtt").read_text(encoding="utf-8")
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello\n")
