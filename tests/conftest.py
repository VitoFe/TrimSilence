import shutil
import subprocess

import numpy as np
import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")

SR = 16000


def bursts(pattern, sr=SR, freq=220.0, amp=0.3, noise=0.003, seed=0):
    """Concatenate (seconds, is_loud) parts into a signal: harmonic tone vs noise floor."""
    rng = np.random.default_rng(seed)
    parts = []
    for seconds, loud in pattern:
        n = int(round(seconds * sr))
        t = np.arange(n) / sr
        x = noise * rng.standard_normal(n)
        if loud:
            x = x + amp * (np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * 2 * freq * t)) / 1.5
        parts.append(x)
    return np.concatenate(parts).astype(np.float32)


def make_media(path, seconds=6.0, video=True, period=2.0, fps=25):
    """Tone for the first half of every period, near-silence for the second half."""
    expr = f"if(lt(mod(t\\,{period})\\,{period / 2})\\,0.3*sin(2*PI*330*t)\\,0.0005*sin(2*PI*50*t))"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if video:
        cmd += ["-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={fps}:d={seconds}"]
    cmd += ["-f", "lavfi", "-i", f"aevalsrc={expr}:s=48000:d={seconds}"]
    if video:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)
    return path


def media_durations(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    result = {}
    for line in out.strip().splitlines():
        kind, dur = line.split(",")[:2]
        result[kind] = float(dur)
    return result


@pytest.fixture(scope="session")
def video_file(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    return make_media(tmp_path_factory.mktemp("media") / "pattern.mp4")


@pytest.fixture(scope="session")
def audio_file(tmp_path_factory):
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    return make_media(tmp_path_factory.mktemp("media") / "pattern.wav", video=False)
