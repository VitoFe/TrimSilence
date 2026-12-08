import json
import subprocess
import sys
from pathlib import Path

import pytest

from trimsilence import EncodeOptions, TrimConfig, analyze, build_pieces, render_analysis, trim
from trimsilence.cli import main
from trimsilence.media import probe
from trimsilence.render import build_filtergraph
from trimsilence.segments import Piece, Segment

from .conftest import media_durations, requires_ffmpeg

ROOT = Path(__file__).resolve().parents[1]


def test_build_pieces_cut_and_speed():
    speech = [Segment(1, 2), Segment(4, 5)]
    assert build_pieces(6, speech) == [Piece(1, 2), Piece(4, 5)]
    speed = build_pieces(6, speech, mode="speed", silence_speed=4)
    assert [p.speed for p in speed] == [4, 1, 4, 1, 4]
    assert sum(p.duration for p in speed) == pytest.approx(6)


def test_build_pieces_removes_fillers_and_snaps():
    pieces = build_pieces(6, [Segment(0.01, 3.0)], cuts=[Segment(1.0, 1.5)], frame_step=0.04)
    assert pieces == [Piece(0.0, 1.0), Piece(1.52, 3.0)] or pieces == [Piece(0.0, 1.0), Piece(1.48, 3.0)]


def test_config_validation():
    with pytest.raises(ValueError):
        TrimConfig(mode="fast").validate()
    with pytest.raises(ValueError):
        TrimConfig(threshold=0.4, neg_threshold=0.6).validate()


@requires_ffmpeg
def test_probe(video_file):
    info = probe(video_file)
    assert info.has_video and info.has_audio
    assert info.fps == pytest.approx(25)
    assert info.duration == pytest.approx(6.0, abs=0.1)


@requires_ffmpeg
def test_filtergraph_has_one_branch_per_piece(video_file):
    info = probe(video_file)
    graph = build_filtergraph([Piece(0, 1), Piece(2, 3, speed=2.0)], info, with_video=True)
    assert "split=2" in graph and "asplit=2" in graph
    assert "atempo=2" in graph and "setpts=(PTS-STARTPTS)/2" in graph
    assert graph.rstrip().endswith("concat=n=2:v=1:a=1[vout][aout]")


@requires_ffmpeg
def test_analyze_energy_finds_three_tones(video_file):
    a = analyze(video_file, TrimConfig(detector="energy"))
    assert len(a.pieces) == 3
    for piece, expected in zip(a.pieces, (0.0, 2.0, 4.0), strict=True):
        assert piece.start == pytest.approx(max(0.0, expected - 0.12), abs=0.1)
        assert piece.duration == pytest.approx(1.0 + (0.12 if expected == 0 else 0.24), abs=0.12)
    stats = a.stats()
    assert 30 < stats["saved_percent"] < 50


@requires_ffmpeg
def test_render_video_keeps_av_in_sync(video_file, tmp_path):
    out = tmp_path / "out.mp4"
    a = trim(video_file, out, detector="energy", encode=EncodeOptions(preset="ultrafast"))
    d = media_durations(out)
    assert d["video"] == pytest.approx(a.output_duration, abs=0.05)
    assert d["audio"] == pytest.approx(a.output_duration, abs=0.05)


@requires_ffmpeg
def test_render_speed_mode(video_file, tmp_path):
    out = tmp_path / "speed.mp4"
    a = analyze(video_file, TrimConfig(detector="energy", mode="speed", silence_speed=4))
    render_analysis(a, out, EncodeOptions(preset="ultrafast"))
    d = media_durations(out)
    assert d["audio"] == pytest.approx(a.output_duration, abs=0.06)
    assert d["video"] == pytest.approx(a.output_duration, abs=0.1)


@requires_ffmpeg
def test_render_audio_only(audio_file, video_file, tmp_path):
    a = trim(audio_file, tmp_path / "out.wav", detector="energy")
    assert media_durations(tmp_path / "out.wav")["audio"] == pytest.approx(a.output_duration, abs=0.02)
    trim(video_file, tmp_path / "from_video.mp3", detector="energy")
    assert list(media_durations(tmp_path / "from_video.mp3")) == ["audio"]


@requires_ffmpeg
def test_cli_dry_run_exports(video_file, tmp_path):
    out = tmp_path / "cli.mp4"
    code = main([str(video_file), "-o", str(out), "-d", "energy", "--dry-run", "--export", "json,edl,labels", "-q"])
    assert code == 0
    assert not out.exists()
    data = json.loads((tmp_path / "cli.json").read_text(encoding="utf-8"))
    assert data["stats"]["pieces"] == 3
    assert data["detector"].startswith("energy")
    assert (tmp_path / "cli.edl").read_text().startswith("TITLE: pattern")
    assert (tmp_path / "cli.labels.txt").exists()


@requires_ffmpeg
def test_cli_batch_to_directory(video_file, audio_file, tmp_path):
    out_dir = tmp_path / "batch"
    code = main([str(video_file), str(audio_file), "-o", str(out_dir), "-d", "energy", "-q", "--preset", "ultrafast"])
    assert code == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["pattern_trimmed.mp4", "pattern_trimmed.wav"]


def test_cli_reports_missing_file(tmp_path):
    assert main([str(tmp_path / "missing.mp4"), "-q"]) == 1


@requires_ffmpeg
def test_legacy_script(audio_file, tmp_path):
    out = tmp_path / "legacy.wav"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "trim_silence.py"), str(audio_file), str(out), "--threshold", "-40"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert media_durations(out)["audio"] < 5.0
