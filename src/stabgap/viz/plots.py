"""Shared figure style, provenance-stamped saving, and calibration plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stabgap.config import provenance

INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
# Fixed categorical order, colour-blind-safe between neighbours. Never cycle it.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORDINAL = ["#84b9f3", "#257de0", "#0e3d7e"]  # light to dark for increasing strength

TASK_LABELS = {"cartpole": "CartPole", "acrobot": "Acrobot", "lunarlander": "LunarLander"}
SHIFT_LABELS = {
    "observation_hue": "Hue rotation",
    "frame_rotation": "Frame rotation",
    "patch_shuffle": "Patch shuffle",
    "background": "Background",
    "camera": "Camera",
    "lighting": "Lighting / noise",
    "brightness_dark": "Brightness (dark)",
    "brightness_light": "Brightness (light)",
    "resolution": "Reduced resolution",
    "physics": "Physics (combined)",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def shift_label(shift: str) -> str:
    """Human-readable shift name, e.g. ``physics-length`` -> ``Physics: length``."""
    if shift.startswith("physics-"):
        return f"Physics: {shift.split('-', 1)[1]}"
    return SHIFT_LABELS[shift]


def save_figure(fig, path: Path, cfg: Any, dpi: int = 200, tight: bool = True) -> Path:
    """Save a PNG with git hash and config in its text metadata, then close the figure.

    ``tight=False`` keeps the exact figure size, e.g. 16:9 for a slide.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {f"stabgap:{k}": v for k, v in provenance(cfg).items()}
    bbox = "tight" if tight else None
    fig.savefig(path, dpi=dpi, bbox_inches=bbox, facecolor="white", metadata=meta)
    plt.close(fig)
    return path


def write_csv(df: pd.DataFrame, path: Path, cfg: Any) -> Path:
    """CSV with provenance in leading ``#`` lines (read with ``pd.read_csv(comment='#')``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for k, v in provenance(cfg).items():
            f.write(f"# {k}: {v}\n")
        df.to_csv(f, index=False)
    return path


def plot_calibration(
    panels: dict[str, dict[str, pd.DataFrame]], title: str, subtitle: str, path: Path, cfg: Any
) -> Path:
    """D(m) curves: one panel per kind of reference policy, one line per shift, with 95% CI bands.

    Args:
        panels: panel title -> shift name -> frame with columns ``m, D, D_lo, D_hi``.
    """
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.0 * n, 4.8), sharey=True, squeeze=False)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for ax, (panel, curves) in zip(axes[0], panels.items(), strict=True):
        for i, (shift, df) in enumerate(curves.items()):
            ax.plot(
                df.m,
                df.D,
                color=SERIES[i],
                marker=markers[i],
                ms=6.5,
                mec="white",
                mew=1.0,
                label=shift_label(shift),
                zorder=3,
                clip_on=False,
            )
            if np.isfinite(df.D_lo).all():
                ax.fill_between(df.m, df.D_lo, df.D_hi, color=SERIES[i], alpha=0.12, lw=0)
        for y in (0, 1):
            ax.axhline(y, color=INK_2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Shift magnitude m")
        ax.set_title(panel, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)
    for y, text in [(0, "reference"), (1, "random")]:
        axes[0][-1].annotate(
            text,
            (1, y),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK_2,
        )
    frames = [df for curves in panels.values() for df in curves.values()]
    # pandas min/max skip the NaN bands of a single-seed run.
    low = min(df[["D", "D_lo"]].min().min() for df in frames)
    high = max(df[["D", "D_hi"]].max().max() for df in frames)
    axes[0][0].set_ylim(min(-0.08, low - 0.05), max(1.15, high + 0.05))
    axes[0][0].set_ylabel("Zero-shot return loss D(m)")
    fig.suptitle(title, x=0.125 / n, y=1.04, ha="left", fontweight="bold")
    fig.text(0.125 / n, 0.965, subtitle, fontsize=9, color=INK_2)
    return save_figure(fig, path, cfg)


def plot_learning_curves(
    histories: dict[str, dict[int, list]], gate: float, title: str, path: Path, cfg: Any
) -> Path:
    """Selection return versus env steps: one panel per observation mode, one line per seed."""
    fig, axes = plt.subplots(
        1, len(histories), figsize=(5.2 * len(histories), 3.4), squeeze=False, sharey=True
    )
    for ax, (mode, by_seed) in zip(axes[0], histories.items(), strict=True):
        for i, (seed, hist) in enumerate(sorted(by_seed.items())):
            steps, score = np.array(hist, float).reshape(-1, 2).T
            ax.plot(steps / 1e3, score, color=SERIES[i], marker="o", ms=4, label=f"seed {seed}")
        ax.axhline(gate, color=INK_2, lw=1.2, ls=(0, (6, 4)))
        ax.annotate(
            f"gate {gate:g}",
            (1, gate),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK_2,
        )
        ax.set_title(f"{mode} observations", loc="left")
        ax.set_xlabel("Training steps (thousands)")
        ax.legend(fontsize=8.5)
    axes[0][0].set_ylabel("Greedy return (selection seeds)")
    fig.suptitle(title, x=0.06, ha="left", fontweight="bold", y=1.03)
    return save_figure(fig, path, cfg)
