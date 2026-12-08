"""Diagnostic figure: loudness, speech probability and the resulting edit."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import Analysis


def plot_analysis(analysis: Analysis, path, max_points: int = 20000) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("plotting needs matplotlib: pip install 'trimsilence[plot]'") from exc

    cfg = analysis.config
    fig, (ax_db, ax_p) = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1]})

    db = analysis.energy_db
    t_db = (np.arange(len(db)) + 0.5) * 0.01
    step = max(1, len(db) // max_points)
    ax_db.plot(t_db[::step], db[::step], lw=0.6, color="#4a5568")
    if analysis.energy_threshold_db is not None:
        ax_db.axhline(analysis.energy_threshold_db, color="#c05621", lw=1, ls="--", label="energy threshold")
        ax_db.legend(loc="upper right", fontsize=8, frameon=False)
    ax_db.set_ylabel("level (dBFS)")
    ax_db.set_ylim(max(-100, float(np.percentile(db, 1)) - 5), 0)

    probs = analysis.probs
    t_p = probs.times()
    step = max(1, len(t_p) // max_points)
    label = f"p(speech): {analysis.detector}"
    ax_p.plot(t_p[::step], probs.values[::step], lw=0.8, color="#2b6cb0", label=label)
    ax_p.axhline(cfg.threshold, color="#2f855a", lw=0.8, ls="--", label="onset")
    offset = cfg.neg_threshold if cfg.neg_threshold is not None else max(0.0, cfg.threshold - 0.15)
    ax_p.axhline(offset, color="#2f855a", lw=0.8, ls=":", label="offset")
    ax_p.set_ylim(-0.02, 1.02)
    ax_p.set_ylabel("p(speech)")
    ax_p.set_xlabel("time (s)")

    for ax in (ax_db, ax_p):
        for piece in analysis.pieces:
            color = "#9ae6b4" if piece.speed == 1.0 else "#fbd38d"
            ax.axvspan(piece.start, piece.end, color=color, alpha=0.35, lw=0)
        for seg in analysis.filler_segments:
            ax.axvspan(seg.start, seg.end, color="#feb2b2", alpha=0.6, lw=0)
    ax_p.legend(loc="center right", fontsize=8, frameon=True, framealpha=0.9, ncol=1)
    stats = analysis.stats()
    fig.suptitle(
        f"{analysis.input.name}: {stats['input_duration']:.1f}s -> {stats['output_duration']:.1f}s "
        f"({stats['saved_percent']:.1f}% removed; green = kept"
        + (", orange = sped up" if cfg.mode == "speed" else "")
        + (", red = fillers" if analysis.filler_segments else "")
        + ")",
        fontsize=10,
    )
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
