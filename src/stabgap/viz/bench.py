"""Render-throughput benchmark and evaluation cost estimate."""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from stabgap.config import load_task_config, provenance
from stabgap.envs import make_base_env, max_episode_steps
from stabgap.viz.plots import TASK_LABELS, shift_label, write_csv
from stabgap.wrappers import SHIFT_TYPES, PixelObs, ShiftWrapper


def _rate(fn: Callable[[], None], seconds: float) -> float:
    """Calls per second over at least ``seconds`` of wall time, after a short warm-up."""
    for _ in range(20):
        fn()
    n, start = 0, time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        fn()
        n += 1
    return n / elapsed


def _stepper(env) -> Callable[[], None]:
    rng = np.random.default_rng(0)
    actions = iter(rng.integers(env.action_space.n, size=1_000_000))
    env.reset(seed=0)

    def step() -> None:
        _, _, terminated, truncated, _ = env.step(int(next(actions)))
        if terminated or truncated:
            env.reset()

    return step


def bench_task(task: str, seconds: float = 2.0) -> pd.DataFrame:
    """Throughput rows for one task: columns ``task, native, case, fps``."""
    cfg = load_task_config(task)
    size = tuple(cfg["frame_size"])
    env = make_base_env(task)
    env.reset(seed=0)
    native = " x ".join(map(str, env.render().shape[:2]))
    stock = make_base_env(task, "stock")
    stock.reset(seed=0)

    cases: list[tuple[str, Callable[[], None]]] = [
        ("step only (no render)", _stepper(make_base_env(task, render_mode=None))),
        ("render only, stock", stock.render),
        ("render only, saturated", env.render),
        ("step + render + resize, stock", _stepper(PixelObs(make_base_env(task, "stock"), size))),
        ("step + render + resize, saturated", _stepper(PixelObs(make_base_env(task), size))),
    ]
    for shift in SHIFT_TYPES:
        wrapped = ShiftWrapper(make_base_env(task), shift, 1.0, frame_size=size)
        cases.append((f"  + {shift_label(shift)}", _stepper(wrapped)))
    rows = [
        {"task": task, "native": native, "case": name, "fps": _rate(fn, seconds)}
        for name, fn in cases
    ]
    return pd.DataFrame(rows)


def eval_cost(
    fps: float, n_points: int, n_episodes: int, steps: int, n_tasks: int
) -> tuple[int, float]:
    """Frames rendered per transition (upper bound) and single-process wall-clock hours."""
    frames = n_points * n_episodes * steps * n_tasks
    return frames, frames / fps / 3600


def run_bench(tasks: list[str], out: Path, seconds: float, cost: dict[str, int]) -> Path:
    """Benchmark ``tasks`` and write ``out`` (Markdown) plus a CSV next to it.

    ``cost`` holds ``n_points, n_episodes, steps, n_tasks`` for the evaluation estimate.
    """
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        df = pd.concat([bench_task(t, seconds) for t in tasks], ignore_index=True)
    finally:
        cv2.setNumThreads(previous)
    cfg = {"seconds": seconds, "cost": cost, "tasks": {t: load_task_config(t) for t in tasks}}
    write_csv(df, out.with_suffix(".csv"), cfg)

    lines = ["# Render throughput", ""]
    lines.append(
        f"Single process, one OpenCV thread, {platform.machine()}, Python "
        f"{platform.python_version()}. Frames are resized to the agent's frame size; shifts run at "
        "m = 1. Values are agent steps (or frames) per second."
    )
    table = df.pivot(index="case", columns="task", values="fps").loc[df.case.unique(), tasks]
    sizes = df.drop_duplicates("task").set_index("task").native
    head = [f"{TASK_LABELS[t]} ({sizes[t]})" for t in tasks]
    lines += ["", "| Case | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(tasks)]
    for case, row in table.iterrows():
        lines.append(f"| {case.strip()} | " + " | ".join(f"{v:,.0f}" for v in row) + " |")

    lines += ["", "## Evaluation cost per task transition", ""]
    lines.append(
        f"{cost['n_points']} evaluation points x {cost['n_episodes']} episodes x T steps x "
        f"{cost['n_tasks']} evaluated tasks, one process, every episode running to T "
        "(an upper bound for CartPole and LunarLander, where episodes can end early). "
        "Policy inference is not included."
    )
    lines += [
        "",
        "| Task | T (agent steps) | Frames | Hours, stock render | Hours, saturated render |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for t in tasks:
        fps = {p: table.loc[f"step + render + resize, {p}", t] for p in ("stock", "saturated")}
        longest = max_episode_steps(t) // load_task_config(t)["action_repeat"]
        for steps in sorted({min(cost["steps"], longest), longest}):
            args = cost["n_points"], cost["n_episodes"], steps, cost["n_tasks"]
            frames, stock_h = eval_cost(fps["stock"], *args)
            _, sat_h = eval_cost(fps["saturated"], *args)
            lines.append(
                f"| {TASK_LABELS[t]} | {steps} | {frames / 1e6:.2f}M "
                f"| {stock_h:.2f} | {sat_h:.2f} |"
            )
    meta = provenance(cfg)
    lines += ["", f"git `{meta['git_hash']}`, config `{meta['config_hash']}`, {meta['created']}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out
