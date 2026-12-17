"""Both metric families on SYNTHETIC curves with a known gap (no agent is trained)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stabgap.evaluation import metrics as M
from stabgap.viz.plots import INK, INK_2, SERIES, save_figure, write_csv

DEMO = {
    "t_switch": 2000,  # gradient updates
    "t_end": 6000,
    "window": 3000,
    "depth": 0.6,
    "fall": 200,
    "recover": 1200,
    "noise_std": 0.02,
    "dense_every": 25,  # evaluation interval for 1000 updates after the switch
    "sparse_every": 100,  # and elsewhere
    "seed": 0,
    "w_evaluations": 10,
}


def synthetic_curves(c: dict) -> pd.DataFrame:
    """Columns ``t, shifted, null``: normalised old-task return with and without a gap."""
    dense = np.arange(c["t_switch"], c["t_switch"] + 1000, c["dense_every"])
    t = np.union1d(np.arange(0, c["t_end"] + 1, c["sparse_every"]), dense).astype(float)
    knots = c["t_switch"] + np.array([0, c["fall"], c["fall"] + c["recover"]])
    dip = np.interp(t, knots, [1.0, 1.0 - c["depth"], 1.0])
    noise = np.random.default_rng(c["seed"]).normal(0, c["noise_std"], (2, len(t)))
    return pd.DataFrame({"t": t, "shifted": dip + noise[0], "null": 1.0 + noise[1]})


def metrics_demo(out: Path, c: dict | None = None) -> list[Path]:
    """Write ``synthetic_gap.png``, the curves and a table of both metric families."""
    c = c or DEMO
    df = synthetic_curves(c)
    gap, null = (
        M.gap_descriptors(df.t, df[k], c["t_switch"], c["window"]) for k in ("shifted", "null")
    )
    learned = [int(np.flatnonzero(df.t == c["t_switch"])[0])]
    row = df.shifted.to_numpy()[None]
    low = M.min_return(row, learned)
    de_lange = {
        "min_return": low,
        f"WF_{c['w_evaluations']}": M.windowed_forgetting(row, c["w_evaluations"]),
        f"WP_{c['w_evaluations']}": M.windowed_plasticity(row, c["w_evaluations"]),
        "wc_trade_off (k = 2, R_current = 1)": M.wc_trade_off(1.0, low, 2),
        "FORG": M.boundary_forgetting(row, learned),
    }
    ours = {**asdict(gap), "excess_gap": M.excess_gap(gap, null)}
    rows = [("De Lange et al.", k, v) for k, v in de_lange.items()]
    rows += [("gap descriptors", k, v) for k, v in ours.items()]
    table = pd.DataFrame(rows, columns=["family", "metric", "value"])
    paths = [
        write_csv(df, out / "synthetic_curves.csv", c),
        write_csv(table, out / "synthetic_metrics.csv", c),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(df.t, df.null, color=SERIES[1], lw=1.6, label="no-shift control (simulated)")
    ax.plot(df.t, df.shifted, color=SERIES[0], label="old task after a switch (simulated)")
    ax.fill_between(
        df.t,
        np.minimum(df.shifted, gap.baseline),
        gap.baseline,
        where=(df.t >= c["t_switch"]) & (df.t <= c["t_switch"] + c["window"]),
        color=SERIES[0],
        alpha=0.12,
        lw=0,
    )
    t0, t_min = c["t_switch"], c["t_switch"] + gap.t_min
    ax.axvline(t0, color=INK_2, lw=1.2, ls=(0, (6, 4)))
    ax.text(t0 - 40, 0.1, "task switch", rotation=90, ha="right", fontsize=9, color=INK_2)
    arrow = dict(arrowstyle="<->", color=INK, lw=1.2, shrinkA=0, shrinkB=0)
    floor = gap.baseline - gap.gap_depth
    ax.annotate("", (t_min, floor), (t_min, gap.baseline), arrowprops=arrow)
    ax.text(t_min + 70, 0.82, f"gap depth\n{gap.gap_depth:.2f}", fontsize=9)
    ax.annotate("", (t0, 0.25), (t0 + gap.t_rec, 0.25), arrowprops=arrow)
    ax.text(t0 + gap.t_rec / 2, 0.17, f"recovery time {gap.t_rec:.0f}", ha="center", fontsize=9)
    ax.text(t_min + 650, 0.5, f"shaded area / W = {gap.aug:.3f}", fontsize=9, color=INK_2)
    ax.set_ylim(0, 1.15)
    ax.set_xlim(0, c["t_end"])
    ax.set_xlabel("Gradient updates")
    ax.set_ylabel("Normalised return of the old task")
    ax.set_title("Synthetic example: what the gap descriptors measure", loc="left", pad=12)
    ax.legend(loc="lower right", fontsize=9)
    paths.append(save_figure(fig, out / "synthetic_gap.png", c))
    print("SYNTHETIC curves, true depth", c["depth"])
    print(table.to_string(index=False))
    return paths
