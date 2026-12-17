"""Shift gallery: every figure shows one fixed environment state, so only the shift varies."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from stabgap.config import load_task_config, provenance
from stabgap.envs import make_base_env
from stabgap.envs.rendering import Frame, resize
from stabgap.shifts.physics import make_adapter
from stabgap.shifts.pixel import CALIBRATED_SHIFTS, apply_pixel_shift, hue
from stabgap.viz.plots import INK_2, ORDINAL, SERIES, SHIFT_LABELS, TASK_LABELS, save_figure
from stabgap.wrappers import PixelObs

MAGNITUDES = (0.0, 0.25, 0.5, 0.75, 1.0)
ENV_SEED = 0
VIDEO_STEP = 24  # background video frame used for the stills

# Selection shown in the presentation figures.
SLIDE_SHIFTS = (
    "observation_hue",
    "brightness_dark",
    "brightness_light",
    "lighting",
    "frame_rotation",
    "resolution",
)
SLIDE_MAGNITUDES = (0.0, 0.25, 0.75)
SLIDE_SIZE = (40 / 3, 7.5)  # inches, the 16:9 slide of PowerPoint and Google Slides


def scripted_action(task: str, t: int) -> int:
    """Fixed open-loop action at step ``t`` that brings each task into an informative pose."""
    if task == "cartpole":
        return (1, 0, 0, 0, 0, 1, 1, 1)[t % 8]
    if task == "acrobot":
        return 2 if (t // 5) % 2 else 0  # pump energy
    return (0, 2, 2, 0, 1, 2)[t % 6]  # lunarlander: mostly main engine


def fixed_state_env(task: str, palette: str | None = None):
    """Env advanced by the configured number of scripted steps from a fixed reset seed."""
    env = make_base_env(task, palette)
    env.reset(seed=ENV_SEED)
    n = load_task_config(task)["gallery"]["warmup_steps"]
    for t in range(n):
        _, _, terminated, truncated, _ = env.step(scripted_action(task, t))
        if terminated or truncated:
            raise RuntimeError(f"gallery script for {task} ends the episode at step {t}")
        if t < n - 1:
            env.render()  # ages the LunarLander flame particles as in a normal rollout
    return env


def shifted(task: str, shift: str, frame: Frame, m: float) -> np.ndarray:
    """``frame`` under ``shift`` at strength ``m``, with the benchmark's configured ranges."""
    return apply_pixel_shift(
        shift,
        frame.rgb,
        m,
        params=load_task_config(task)["shifts"][shift],
        seed=0,
        mask=frame.mask,
        background_rgb=frame.background_rgb,
        t=VIDEO_STEP,
    )


def _scaled(frame: Frame, size: tuple[int, int]) -> Frame:
    return Frame(resize(frame.rgb, size), frame.background_rgb, resize(frame.mask, size))


def _show(ax, img: np.ndarray) -> None:
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def shift_grid(task: str, out: Path, cfg: dict) -> list[Path]:
    """Shift-by-magnitude grids (display and agent resolution) plus the individual frames."""
    native = fixed_state_env(task).unwrapped.render_frame(None, with_mask=True)
    h, w = cfg["frame_size"]
    agent_dir = f"{h}x{w}"
    for shift in CALIBRATED_SHIFTS:
        for m in MAGNITUDES:
            for name, frame in (("native", native), (agent_dir, _scaled(native, (h, w)))):
                path = out / name / f"{shift}_m{m:.2f}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), shifted(task, shift, frame, m)[..., ::-1])

    paths = []
    for suffix, size, note in (
        ("", (4 * h, 4 * w), f"agent's square view, drawn at {4 * h}x{4 * w}"),
        (f"_{agent_dir}", (h, w), f"exact {agent_dir} agent input"),
    ):
        path = out / f"shift_grid{suffix}.png"
        paths.append(_grid_figure(task, CALIBRATED_SHIFTS, _scaled(native, size), note, path, cfg))
    return paths


def _two_lines(shift: str) -> str:
    """Shift label broken over two lines where it is long."""
    label = SHIFT_LABELS[shift]
    for a, b in ((" / ", " /\n"), (" (", "\n("), ("Reduced ", "Reduced\n")):
        label = label.replace(a, b)
    return label


def _grid_figure(
    task: str, shifts: tuple[str, ...], frame: Frame, note: str, path: Path, cfg: dict
) -> Path:
    """One row per shift, one column per magnitude, all from the same ``frame``."""
    rows, cols = len(shifts), len(MAGNITUDES)
    fig, axes = plt.subplots(rows, cols, figsize=(1.75 * cols + 0.9, 1.75 * rows + 0.6))
    for i, shift in enumerate(shifts):
        for j, m in enumerate(MAGNITUDES):
            _show(axes[i, j], shifted(task, shift, frame, m))
            if i == 0:
                axes[i, j].set_title(f"m = {m:g}")
        axes[i, 0].set_ylabel(_two_lines(shift), color="#191919")
    fig.subplots_adjust(wspace=0.04, hspace=0.04, top=0.93)
    fig.suptitle(
        f"{TASK_LABELS[task]}: one state under each observation shift ({note})",
        fontsize=11,
        y=0.985,
    )
    return save_figure(fig, path, cfg, dpi=220)


def _cell(fig, left: float, top: float, size: float):
    """Square axes at a position given in inches from the top-left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes((left / w, 1 - (top + size) / h, size / w, size / h))


def _text(fig, x: float, y: float, text: str, **kwargs) -> None:
    """Figure text at a position given in inches from the top-left corner."""
    w, h = fig.get_size_inches()
    fig.text(x / w, 1 - y / h, text, **{"va": "center", "ha": "center", **kwargs})


def task_slide(task: str, frame: Frame, path: Path, cfg: dict) -> Path:
    """16:9 figure of one task: a column per shift, a row per magnitude."""
    size, gap, left, top = 1.88, 0.08, 1.3, 1.4
    fig = plt.figure(figsize=SLIDE_SIZE)
    _text(fig, left, 0.42, TASK_LABELS[task], fontsize=24, fontweight="bold", ha="left")
    for j, shift in enumerate(SLIDE_SHIFTS):
        x = left + j * (size + gap)
        _text(fig, x + size / 2, top - 0.36, _two_lines(shift), fontsize=15)
        for i, m in enumerate(SLIDE_MAGNITUDES):
            _show(_cell(fig, x, top + i * (size + gap), size), shifted(task, shift, frame, m))
    for i, m in enumerate(SLIDE_MAGNITUDES):
        y = top + i * (size + gap) + size / 2
        _text(fig, left - 0.12, y, f"m = {m:g}", fontsize=15, ha="right")
    return save_figure(fig, path, cfg, tight=False)


def overview_slide(frames: dict[str, Frame], path: Path, cfg: dict) -> Path:
    """16:9 figure of all tasks: a row per shift, and a block of magnitudes per task."""
    size, gap, block_gap, top, label = 0.99, 0.05, 0.28, 1.06, 1.75
    n = len(SLIDE_MAGNITUDES)
    block = n * size + (n - 1) * gap
    width = label + len(frames) * block + (len(frames) - 1) * block_gap
    left = (SLIDE_SIZE[0] - width) / 2 + label  # centres labels and frames together
    fig = plt.figure(figsize=SLIDE_SIZE)
    for i, shift in enumerate(SLIDE_SHIFTS):
        y = top + i * (size + gap) + size / 2
        _text(fig, left - 0.18, y, _two_lines(shift), fontsize=15, ha="right")
    for k, (task, frame) in enumerate(frames.items()):
        x0 = left + k * (block + block_gap)
        _text(fig, x0 + block / 2, 0.4, TASK_LABELS[task], fontsize=20, fontweight="bold")
        for j, m in enumerate(SLIDE_MAGNITUDES):
            x = x0 + j * (size + gap)
            _text(fig, x + size / 2, top - 0.2, f"m = {m:g}", fontsize=13)
            for i, shift in enumerate(SLIDE_SHIFTS):
                _show(_cell(fig, x, top + i * (size + gap), size), shifted(task, shift, frame, m))
    return save_figure(fig, path, cfg, tight=False)


def make_presentation(tasks: list[str], out: Path) -> list[Path]:
    """Figures of ``SLIDE_SHIFTS`` at agent resolution.

    Per task: the full grid ``out/<task>/shift_grid_selected_<size>.png`` and the slide
    ``out/presentation/<task>.png``. Together: ``out/presentation/all_tasks.png``.
    """
    paths, frames, cfgs = [], {}, {}
    for task in tasks:
        cfg = cfgs[task] = load_task_config(task)
        h, w = cfg["frame_size"]
        native = fixed_state_env(task).unwrapped.render_frame(None, with_mask=True)
        frame = frames[task] = _scaled(native, (h, w))
        path = out / task / f"shift_grid_selected_{h}x{w}.png"
        note = f"exact {h}x{w} agent input"
        paths.append(_grid_figure(task, SLIDE_SHIFTS, frame, note, path, cfg))
        paths.append(task_slide(task, frame, out / "presentation" / f"{task}.png", cfg))
    if len(tasks) > 1:
        paths.append(overview_slide(frames, out / "presentation" / "all_tasks.png", cfgs))
    return paths


def palette_comparison(task: str, out: Path, cfg: dict) -> tuple[Path, dict[str, float]]:
    """Stock versus saturated render under a 180-degree hue rotation, with mean pixel change."""
    change, frames = {}, {}
    for name in ("stock", "saturated"):
        rgb = fixed_state_env(task, name).render()
        rotated = hue(rgb, 1.0, max_angle_deg=180.0)
        frames[name] = (rgb, rotated)
        change[name] = float(np.abs(rotated.astype(int) - rgb).mean())
    fig = plt.figure(figsize=(10.5, 4.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.08, hspace=0.08)
    for i, name in enumerate(frames):
        for j, img in enumerate(frames[name]):
            ax = fig.add_subplot(grid[i, j])
            _show(ax, img)
            for s in ax.spines.values():
                s.set_visible(True)
            if i == 0:
                ax.set_title(("Original", "Hue rotated by 180 degrees")[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{name} palette", color="#191919")
    ax = fig.add_subplot(grid[:, 2])
    ax.set_position(ax.get_position().translated(0.07, 0).shrunk(0.9, 0.86))
    ax.bar(list(change), list(change.values()), width=0.35, color=SERIES[0])
    for i, v in enumerate(change.values()):
        ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 4), textcoords="offset points", ha="center")
    ax.margins(x=0.35, y=0.12)
    ax.grid(axis="x", visible=False)
    ax.set_title("Mean absolute pixel change\n(0-255 units, native frame)", fontsize=10, loc="left")
    fig.suptitle(f"{TASK_LABELS[task]}: does a hue shift change the picture?", y=0.99)
    return save_figure(fig, out / "palette_comparison.png", cfg), change


def _physics_quantity(task: str, env) -> float:
    u = env.unwrapped
    if task == "cartpole":
        return float(np.rad2deg(u.state[2]))
    if task == "acrobot":
        return float(-np.cos(u.state[0]) - np.cos(u.state[0] + u.state[1]))
    return float(u.lander.position.y - u.helipad_y)


PHYSICS_YLABEL = {
    "cartpole": "Pole angle (degrees)",
    "acrobot": "Tip height (link lengths)",
    "lunarlander": "Height above pad (Box2D units)",
}


def physics_figure(task: str, out: Path, cfg: dict) -> tuple[Path, float]:
    """Identical first pictures (top) but diverging open-loop dynamics (bottom).

    Returns the path and the largest mean pixel difference between the first frames.
    """
    phys = cfg["physics"]
    groups = {"combined": phys["default"], **phys["groups"]}
    strengths = (0.0, 0.5, 1.0)
    horizon = {"cartpole": 60, "acrobot": 80, "lunarlander": 130}[task]
    n = len(groups)
    cols = n if n <= 4 else 3
    rows = -(-n // cols)
    fig = plt.figure(figsize=(3.5 * cols, 2.2 + 2.9 * rows), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.2, 2.9 * rows])

    first = []
    for m in strengths:
        env = make_base_env(task)
        make_adapter(env).apply(m, phys["delta_max"], phys["default"], phys.get("additive"))
        env.reset(seed=ENV_SEED)
        first.append(env.render())
    worst = max(float(np.abs(f.astype(int) - first[0]).mean()) for f in first[1:])
    for ax, m, f in zip(top.subplots(1, 3), strengths, first, strict=True):
        _show(ax, f)
        ax.set_title(f"first frame, $\\delta$ = {m * phys['delta_max']:g}", fontsize=10)

    axes = np.atleast_1d(bottom.subplots(rows, cols)).ravel()
    for ax, (name, signs) in zip(axes, groups.items(), strict=False):
        for m, color in zip(strengths, ORDINAL, strict=True):
            env = make_base_env(task, render_mode=None)
            make_adapter(env).apply(m, phys["delta_max"], signs, phys.get("additive"))
            env.reset(seed=ENV_SEED)
            ys = [_physics_quantity(task, env)]
            for t in range(horizon):
                terminated = env.step(scripted_action(task, t))[2]
                ys.append(_physics_quantity(task, env))
                if terminated:
                    break
            wind = all(k in phys.get("additive", {}) for k in signs)
            label = f"m = {m:g}" if wind else f"$\\delta$ = {m * phys['delta_max']:g}"
            ax.plot(ys, color=color, label=label)
            if terminated:
                ax.plot(len(ys) - 1, ys[-1], "o", ms=8, color=color, mec="white", mew=1.5)
        arrows = ", ".join(
            f"{k.replace('LINK_', '').replace('_power', '').lower()} {'+' if s > 0 else '−'}"
            for k, s in signs.items()
        )
        ax.set_title(name, loc="left", pad=18)
        ax.text(0, 1.02, arrows, transform=ax.transAxes, fontsize=6.5, color=INK_2, va="bottom")
        ax.set_xlabel("Step")
        ax.legend(fontsize=8)
    for ax in axes[n:]:
        ax.set_visible(False)
    for r in range(rows):
        axes[r * cols].set_ylabel(PHYSICS_YLABEL[task])
    fig.suptitle(
        f"{TASK_LABELS[task]}: same picture, different physics "
        "(fixed seed and action script; dots mark episode ends)"
    )
    return save_figure(fig, out / "physics_shift.png", cfg), worst


def frame_stack_strip(task: str, out: Path, cfg: dict) -> Path:
    """The stacked agent frames at one step, and the first-to-last difference."""
    env = PixelObs(make_base_env(task), tuple(cfg["frame_size"]))
    env.reset(seed=ENV_SEED)
    frames = [env.step(scripted_action(task, t))[0] for t in range(cfg["gallery"]["warmup_steps"])][
        -cfg["frame_stack"] :
    ]
    k = len(frames)
    fig, axes = plt.subplots(1, k + 1, figsize=(2.5 * (k + 1), 2.9))
    for i, f in enumerate(frames):
        _show(axes[i], f)
        lag = k - 1 - i
        axes[i].set_title(f"t − {lag}" if lag else "t")
    diff = np.abs(frames[-1].astype(int) - frames[0]).max(axis=2)
    # Stretched to its own maximum: the true change between frames is small.
    axes[-1].imshow(diff, cmap="gray", vmin=0, vmax=max(diff.max(), 1), interpolation="nearest")
    axes[-1].set_xticks([])
    axes[-1].set_yticks([])
    axes[-1].grid(False)
    axes[-1].set_title(f"|t − (t − {k - 1})|, rescaled\n(max change {diff.max()} of 255)")
    fig.suptitle(
        f"{TASK_LABELS[task]}: {k} stacked frames; motion shows only in the difference", y=1.02
    )
    return save_figure(fig, out / "frame_stack.png", cfg)


def make_gallery(task: str, out: Path) -> list[Path]:
    """All gallery outputs for one task under ``out/<task>/``, plus ``manifest.json``."""
    cfg = load_task_config(task)
    out = out / task
    paths = shift_grid(task, out, cfg)
    path, change = palette_comparison(task, out, cfg)
    paths.append(path)
    path, first_frame_diff = physics_figure(task, out, cfg)
    paths.append(path)
    paths.append(frame_stack_strip(task, out, cfg))
    manifest = {
        **provenance(cfg),
        "env_seed": ENV_SEED,
        "video_step": VIDEO_STEP,
        "hue_180_mean_abs_change": change,
        "physics_first_frame_max_mean_abs_diff": first_frame_diff,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    paths.append(out / "manifest.json")
    print(
        f"{task}: mean |change| under 180-degree hue rotation: "
        + ", ".join(f"{k} {v:.2f}" for k, v in change.items())
        + f" (of 255); physics first-frame difference {first_frame_diff:.3f}"
    )
    return paths
