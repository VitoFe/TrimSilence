# TrimSilence 🤫🎬

Cut the silences, and optionally the "um"s and "uh"s, out of videos, lectures, screen recordings and podcasts.

TrimSilence finds speech with a neural voice activity detector (Silero VAD or TEN VAD) or a self-calibrating loudness meter. It can find filler words with Whisper word timestamps, and it renders the edit with a single ffmpeg pass so audio and video stay frame-accurate and in sync. It can also export the cut list to your editor (EDL), Audacity labels, JSON, and re-timed subtitles.

![Analysis of a 28 s clip: loudness, Silero speech probability and the kept regions](docs/example_analysis.png)

*`trimsilence demo.mp4 --plot`: top, loudness in dBFS; bottom, Silero's speech probability with the hysteresis thresholds. Green regions are kept: 28.6 s became 15.5 s.*

## Features

- **Neural speech detection.** [Silero VAD v6](https://github.com/snakers4/silero-vad) (batched ONNX: 19 minutes of audio analysed in under 2 s on a CPU in our test) and [TEN VAD](https://github.com/TEN-framework/ten-vad). Background noise, breathing and keyboard clicks are much less likely to count as speech than with a plain dB threshold.
- **No threshold guessing.** The classic energy detector picks its dB threshold automatically with Otsu's method, so it still works on quiet or noisy recordings without tuning.
- **Detector fusion.** Combine models with `--detector silero+ten`; their probability tracks are averaged.
- **Robust post-processing.** Two-threshold (hysteresis) binarization, minimum speech and silence durations, padding, and cut points moved to the quietest nearby frame, so cuts avoid landing in the middle of a sound.
- **Filler-word removal.** `--remove-fillers` uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) word timestamps to cut "um", "uh", "ehm", "äh", "euh" and more, with prompting that keeps Whisper from silently dropping disfluencies. It also works with verbatim models such as [CrisperWhisper](https://github.com/nyrahealth/CrisperWhisper).
- **Two editing styles.** Jump cuts (`--mode cut`), or fast-forward through silences (`--mode speed --silence-speed 8`) to keep the visual context of screen recordings.
- **Clean renders.** One ffmpeg filter graph and a single decode. Every cut is snapped to a video frame, and the audio fades for a few milliseconds at each cut to avoid clicks.
- **Exports.** CMX3600 EDL for your video editor, Audacity label tracks, JSON with every decision, and SRT/VTT subtitles re-timed to the edited video.
- **Audio too.** WAV, MP3, M4A, FLAC and other audio inputs work. Writing `-o talk.mp3` from a video produces an audio-only output.
- **Batch mode, a diagnostic plot, a Python API and a test suite.**

## How it works

```mermaid
flowchart LR
    A[input video / audio] -->|ffmpeg decode, 16 kHz mono| B[audio]
    B --> C{detector}
    C -->|Silero VAD / TEN VAD / energy + Otsu| D[speech probability per frame]
    D --> E[hysteresis + min durations + padding + snap to quiet frames]
    B -.->|optional| W[Whisper word timestamps]
    W -.-> F[filler words]
    E --> G[speech segments]
    F -.->|subtract| G
    G --> H[pieces, snapped to video frames]
    H -->|trim/atrim + concat filter graph| I[output media]
    H --> J[EDL / JSON / labels / SRT]
```

Every detector produces the same thing: a speech probability for each short frame. The loudness detector maps dB to a pseudo-probability with a logistic curve around its threshold. A shared post-processor turns any track into segments:

1. **Hysteresis.** Speech starts when the probability reaches `--threshold` (0.5) and ends only when it drops below `--neg-threshold` (0.35 by default). This removes the flicker a single threshold produces.
2. **Cleanup.** Bursts shorter than `--min-speech` are dropped, segments are padded by `--padding`, and each cut point is moved to the quietest frame within 50 ms, never into detected speech.
3. **Minimum silence.** Gaps shorter than `--min-silence` are kept, so natural pauses between words survive.
4. **Frame snapping.** Cut points are rounded to the video frame grid, so audio and video are cut at the same instant and never drift.

## Installation

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org/download.html) (with `ffprobe`) on your `PATH`:

```powershell
winget install ffmpeg
```

On macOS use `brew install ffmpeg`; on Debian/Ubuntu, `sudo apt install ffmpeg`.

Then install TrimSilence with the extras you want:

```powershell
pip install "trimsilence[silero] @ git+https://github.com/VitoFe/TrimSilence"
```

| Extra | Adds | Size |
|---|---|---|
| *(none)* | energy detector, rendering, exports | numpy only |
| `silero` | Silero VAD (recommended) | pulls in PyTorch (the CPU build is enough) |
| `ten` | TEN VAD | about 1 MB |
| `whisper` | filler-word removal and subtitles | faster-whisper; models download on first use |
| `plot` | `--plot` diagnostic figure | matplotlib |
| `all` | everything above | |

For development:

```powershell
git clone https://github.com/VitoFe/TrimSilence; cd TrimSilence; pip install -e ".[all,dev]"
```

## Quick start

```powershell
trimsilence talk.mp4
```

This writes `talk_trimmed.mp4` using the best installed detector. Other common runs:

```powershell
# choose the output, cut pauses longer than 0.6 s, keep 0.2 s of breathing room
trimsilence talk.mp4 -o talk_short.mp4 --min-silence 0.6 --padding 0.2

# remove filler words too (set the language for the best recall)
trimsilence talk.mp4 --remove-fillers --language en

# screen recording: fast-forward silences at 6x instead of cutting, add subtitles
trimsilence tutorial.mp4 --mode speed --silence-speed 6 --export srt

# look before you cut: analyse only, write the cut list, an EDL and a plot
trimsilence podcast.wav --dry-run --export json,edl,labels --plot

# a whole folder
trimsilence lectures/*.mp4 -o trimmed/

# see which detectors are installed
trimsilence --list-detectors
```

The original command still works and behaves as before (energy detector, fixed dB threshold):

```powershell
python trim_silence.py input.mp4 output.mp4 --threshold -45
```

## Detectors

| `--detector` | Type | Best for | Notes |
|---|---|---|---|
| `silero` | LSTM VAD, 32 ms frames | most recordings, noisy rooms | default when installed; MIT licence |
| `ten` | frame VAD, 16 ms frames | tight speech-to-silence transitions | very fast; Apache 2.0 with extra conditions |
| `energy` | RMS loudness + Otsu | clean studio audio, no ML dependencies | `--energy-threshold -40` fixes the level in dBFS |
| `silero+ten` | late fusion (mean) | squeezing out a bit more robustness | any `+` combination works |
| `auto` | | | silero, then ten, then energy |

`--threshold` applies to every detector because all of them output probabilities. Raise it (for example to 0.6) if breaths or background voices are kept; lower it (0.35) if quiet speech is cut.

## Removing filler words

`--remove-fillers` transcribes the audio with Whisper and cuts the hesitation tokens, widening each cut into the surrounding pause while leaving about 0.2 s, so the words on either side don't collide.

- Stock Whisper tends to "clean up" speech and omit fillers. When `--language` is set, TrimSilence primes the decoder with a disfluent prompt (the technique described in OpenAI's speech-to-text prompting guide), which noticeably improves recall. Prompts are included for `en`, `it`, `de`, `fr` and `es`.
- Bigger models catch more fillers: `--whisper-model small` is the CPU-friendly default, and `large-v3-turbo` is a good choice on a GPU.
- For the best filler recall, use a verbatim model: `--whisper-model nyralabs/faster_CrisperWhisper`. CrisperWhisper is fine-tuned to transcribe every "um" and "uh" with tighter word timestamps. Its weights are licensed **CC BY-NC 4.0 (non-commercial)**.
- The built-in list covers pure hesitations only (um, uh, erm, ehm, hmm, mhm, äh, ähm, öhm, euh). Words that can be real words, like "like", "so" or "basically", are never removed unless you ask: `--filler-words like,basically`.

The same transcript produces subtitles: `--export srt` or `--export vtt` writes cues re-timed to the edited output, so they line up with the trimmed video.

## Options

Run `trimsilence -h` for the full list.

| Option | Default | Meaning |
|---|---|---|
| `-d, --detector` | `auto` | `energy`, `silero`, `ten`, or `a+b` to fuse |
| `-t, --threshold` | `0.5` | speech probability that starts speech |
| `--neg-threshold` | threshold − 0.15 | probability that ends speech |
| `--energy-threshold DB` | auto (Otsu) | fixed level for the energy detector |
| `--min-silence` | `0.4` | only silences at least this long (s) are removed |
| `--min-speech` | `0.1` | shorter detections are treated as noise |
| `--padding` | `0.12` | seconds kept before and after speech |
| `--no-refine` | off | don't move cuts to the quietest nearby frame |
| `--mode` | `cut` | `cut` silences or `speed` them up |
| `--silence-speed` | `8` | playback speed of silences in speed mode |
| `--remove-fillers` | off | cut filler words (needs `[whisper]`) |
| `--language` | auto | language code; improves filler recall |
| `--whisper-model` | `small` | any faster-whisper model or Hugging Face repo id |
| `-n, --dry-run` | off | analyse and export only |
| `--export` | | `json,edl,labels,srt,vtt` |
| `--plot [PNG]` | | save the diagnostic figure |
| `--crf`, `--preset` | `18`, `medium` | x264/x265 quality and speed |
| `--video-codec`, `--audio-codec` | from extension | any ffmpeg encoder, e.g. `h264_nvenc` |
| `--fade-ms` | `8` | audio fade at every cut |
| `--ffmpeg-args` | | extra arguments for the encoder |

## Exports

| Format | File | Use |
|---|---|---|
| `json` | `name.json` | every decision: speech segments, pieces, fillers, transcript, timings |
| `edl` | `name.edl` | standard CMX3600 edit list (the format DaVinci Resolve and Premiere import) for fine-tuning the rough cut in your editor; sped-up pieces carry `M2` speed lines |
| `labels` | `name.labels.txt` | Audacity label track marking removed silences and fillers |
| `srt` / `vtt` | `name.srt` / `name.vtt` | subtitles re-timed to the edited media (needs Whisper) |

## Python API

```python
from trimsilence import TrimConfig, EncodeOptions, analyze, render_analysis, trim

# one call
analysis = trim("talk.mp4", "talk_short.mp4", detector="silero", remove_fillers=True, language="en")
print(analysis.stats())  # input/output duration, seconds and percent saved, number of pieces, fillers

# or analyse first, inspect, then render
analysis = analyze("talk.mp4", TrimConfig(detector="silero+ten", min_silence=0.6, mode="speed"))
for piece in analysis.pieces[:5]:
    print(piece.start, piece.end, piece.speed)
render_analysis(analysis, "talk_short.mp4", EncodeOptions(video_codec="h264_nvenc"))
```

Detectors are plain classes (`Detector.detect(audio, sample_rate) -> SpeechProbs`), so adding a new model takes one class and one line in `trimsilence/detectors/__init__.py`.

## Performance

Measured on the development machine (CPU only):

- Silero VAD with the batched sequence ONNX model: 19 minutes of audio in 1.7 s, plus about 4 s of one-time PyTorch import.
- TEN VAD: 28 s of audio in 0.2 s.
- Rendering a 10-minute 720p video with 300 cuts (`--preset veryfast`) took 43 s; a plain transcode of the same file took 41 s, so the cutting itself adds little.

## Project layout

```
src/trimsilence/
  cli.py          command-line interface
  pipeline.py     TrimConfig, analyze(), trim()
  media.py        ffprobe/ffmpeg decoding
  detectors/      energy (Otsu), silero, ten, ensemble
  activity.py     probability tracks, hysteresis, boundary refinement
  segments.py     interval algebra and the input -> output timeline
  transcribe.py   faster-whisper, filler detection, subtitle cues
  render.py       ffmpeg filter-graph renderer
  exporters.py    JSON, EDL, Audacity labels, SRT, VTT
  plot.py         diagnostic figure
trim_silence.py   backwards-compatible wrapper for the original script
tests/            pytest suite (synthetic media generated with ffmpeg)
```

Run the tests with `pytest`. Tests that need ffmpeg, Silero or TEN skip themselves when those are missing.

## Roadmap

- Transcript-based editing: delete words in the transcript, render the result.
- Remove repeated words and false starts ("I I think", "we went, we drove").
- Speech-enhancement front end (for example DeepFilterNet) for very noisy recordings, and vocal separation for speech over loud music.
- OpenTimelineIO / FCPXML export.
- GPU batching for long-form archives.

## References

- Silero Team. *Silero VAD: pre-trained enterprise-grade Voice Activity Detector.* https://github.com/snakers4/silero-vad
- TEN Team (Agora). *TEN VAD.* https://github.com/TEN-framework/ten-vad
- A. Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). arXiv:2212.04356, 2022.
- SYSTRAN. *faster-whisper.* https://github.com/SYSTRAN/faster-whisper
- L. Wagner, B. Thallinger, M. Zusag. *CrisperWhisper: Accurate Timestamps on Verbatim Speech Transcriptions.* arXiv:2408.16589, 2024.
- N. Otsu. *A Threshold Selection Method from Gray-Level Histograms.* IEEE Trans. Systems, Man, and Cybernetics 9(1), 1979.
- H. Bredin et al. *pyannote.audio: neural building blocks for speaker diarization.* ICASSP 2020. The onset/offset binarization used here follows the same idea.

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)). Optional models keep their own licences: Silero VAD (MIT), TEN VAD (Apache 2.0 with additional conditions), Whisper and faster-whisper (MIT), CrisperWhisper weights (CC BY-NC 4.0).
