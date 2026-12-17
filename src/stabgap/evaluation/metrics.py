"""Continual-evaluation metrics, in two families that must not be mixed up.

1. De Lange et al. (2023, arXiv:2205.13452), applied to returns instead of accuracies:
   :func:`min_return`, :func:`windowed_forgetting` (WF_w), :func:`windowed_plasticity` (WP_w),
   :func:`wc_trade_off`, and the standard task-boundary metric :func:`boundary_forgetting` (FORG).
   Windows count *evaluations*.
2. Our own gap descriptors of one old task around one transition: :func:`gap_descriptors`,
   :func:`excess_gap`, :func:`restricted_mean_recovery`. Windows are *times*, in the unit of the
   time axis (for example gradient updates).

All expect normalised returns (:func:`normalise_return`): 0 = random policy, 1 = reference policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def normalise_return(r, r_rand: float, r_ref: float) -> np.ndarray:
    """``(r - r_rand) / (r_ref - r_rand)``; not clipped."""
    if r_ref == r_rand:
        raise ValueError("r_ref equals r_rand")
    return (np.asarray(r, float) - r_rand) / (r_ref - r_rand)


def _matrix(returns) -> np.ndarray:
    r = np.atleast_2d(np.asarray(returns, float))
    if not np.isfinite(r).all():
        raise ValueError("returns must be finite")
    return r


# ----------------------------------------------------------------- family 1: De Lange et al.
def min_return(returns, learned_at: Sequence[int]) -> float:
    """min-ACC for returns: mean over earlier tasks of their worst evaluation after learning.

    Args:
        returns: shape (n_earlier_tasks, n_evaluations), normalised returns.
        learned_at: per task, index of the evaluation at the end of its own training. The minimum
            runs over strictly later evaluations.
    """
    r = _matrix(returns)
    if len(learned_at) != len(r):
        raise ValueError("learned_at needs one entry per task")
    if any(not 0 <= i < r.shape[1] - 1 for i in learned_at):
        raise ValueError("every task needs at least one evaluation after it was learned")
    return float(np.mean([row[i + 1 :].min() for row, i in zip(r, learned_at, strict=True)]))


def _max_windowed_drop(x: np.ndarray, w: int) -> float:
    """Largest ``x[m] - x[n]`` with m < n inside any window of ``w`` consecutive points."""
    if w < 2:
        raise ValueError("a window needs at least two evaluations")
    if len(x) < 2:
        raise ValueError("a curve needs at least two evaluations")
    return float(max((x[:-lag] - x[lag:]).max() for lag in range(1, min(w, len(x)))))


def windowed_forgetting(returns, w: int) -> float:
    """WF_w: largest drop within ``w`` consecutive evaluations, averaged over tasks (rows).

    Negative if a curve only ever rises, as in the original definition.
    """
    return float(np.mean([_max_windowed_drop(row, w) for row in _matrix(returns)]))


def windowed_plasticity(returns, w: int) -> float:
    """WP_w: largest rise within ``w`` consecutive evaluations, averaged over tasks (rows)."""
    return float(np.mean([_max_windowed_drop(-row, w) for row in _matrix(returns)]))


def wc_trade_off(r_current: float, min_ret: float, k: int) -> float:
    """WC-ACC for returns: ``r_current / k + (1 - 1/k) * min_ret`` while learning the k-th task."""
    if k < 1:
        raise ValueError("k counts tasks from 1")
    return r_current if k == 1 else r_current / k + (1 - 1 / k) * min_ret


def boundary_forgetting(returns, learned_at: Sequence[int], final: int = -1) -> float:
    """FORG: return right after learning minus return at evaluation ``final``, mean over tasks.

    It only looks at task boundaries, so it is blind to a gap that has recovered by then.
    """
    r = _matrix(returns)
    return float(np.mean([row[i] - row[final] for row, i in zip(r, learned_at, strict=True)]))


# -------------------------------------------------------------------- family 2: gap descriptors
@dataclass(frozen=True)
class GapDescriptors:
    """Shape of one stability gap. Times are relative to the transition, in time-axis units."""

    baseline: float  # a_j, mean of the last evaluations before the transition
    gap_depth: float  # a_j minus the smoothed minimum in the window
    t_min: float  # time of that minimum
    aug: float  # mean shortfall max(0, a_j - R) over the window, in return units
    t_rec: float  # recovery time, 0 if the curve never leaves the tolerance band, NaN if censored
    censored: bool  # True if recovery was not seen within the window
    window: float  # observed part of the requested window
    window_complete: bool  # False if the recording ends before the window does


def median_of_3(x) -> np.ndarray:
    """Running median over 3 points; the two end points are kept as they are."""
    x = np.asarray(x, float)
    padded = np.pad(x, 1, mode="edge")
    return np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)


def gap_descriptors(
    t,
    r,
    t_switch: float,
    window: float,
    eps: float = 0.05,
    tau: int = 5,
    n_baseline: int = 5,
) -> GapDescriptors:
    """Describe the dip of an old task's return after a transition.

    Args:
        t: evaluation times, strictly increasing, not necessarily uniform.
        r: normalised return of the old task at ``t``.
        t_switch: transition time t_k. Evaluations before it form the baseline.
        window: W > 0; the gap is described on [t_switch, t_switch + W].
        eps: tolerance below the baseline that counts as recovered (return units).
        tau: number of consecutive evaluations that must be within tolerance.
        n_baseline: evaluations averaged for the baseline (fewer if fewer exist).

    If the recording ends inside the window, the observed part is used for every quantity and
    ``window_complete`` is False.
    """
    t, r = np.asarray(t, float), np.asarray(r, float)
    if t.shape != r.shape or t.ndim != 1:
        raise ValueError("t and r must be 1-D and of equal length")
    if not (np.isfinite(t).all() and np.isfinite(r).all()) or (np.diff(t) <= 0).any():
        raise ValueError("t must be strictly increasing and all values finite")
    if window <= 0 or tau < 1 or n_baseline < 1:
        raise ValueError("window, tau and n_baseline must be positive")
    before = r[t < t_switch]
    t_end = min(t_switch + window, t[-1])
    inside = (t >= t_switch) & (t <= t_end)
    if len(before) == 0 or not inside.any() or t_end <= t_switch:
        raise ValueError("need evaluations before the transition and inside the window")
    baseline = float(before[-n_baseline:].mean())

    ti, ri = t[inside], r[inside]
    # Smooth the full curve first, so that points at the window edges see their neighbours.
    smooth = median_of_3(r)[inside]
    i_min = int(smooth.argmin())

    # Integrate over exactly [t_switch, t_end]; the shortfall at the edges is interpolated.
    grid = np.unique(np.concatenate([[t_switch], ti, [t_end]]))
    shortfall = np.interp(grid, t, np.maximum(0.0, baseline - r))
    aug = float(np.trapezoid(shortfall, grid) / (t_end - t_switch))

    ok = ri >= baseline - eps
    t_rec, censored = float("nan"), True
    if ok.all():
        t_rec, censored = 0.0, False
    else:
        for i in range(i_min, len(ri) - tau + 1):
            if ok[i : i + tau].all():
                t_rec, censored = float(ti[i] - t_switch), False
                break
    return GapDescriptors(
        baseline=baseline,
        gap_depth=float(baseline - smooth[i_min]),
        t_min=float(ti[i_min] - t_switch),
        aug=aug,
        t_rec=t_rec,
        censored=censored,
        window=float(t_end - t_switch),
        window_complete=bool(t[-1] >= t_switch + window),
    )


def excess_gap(gap: GapDescriptors, null: GapDescriptors) -> float:
    """Gap depth minus that of a no-shift control run evaluated on the same time grid.

    The depth of a minimum over noisy evaluations is positive even without any gap; the control
    removes that bias.
    """
    return gap.gap_depth - null.gap_depth


def restricted_mean_recovery(gaps: Sequence[GapDescriptors], window: float) -> float:
    """Mean of ``min(t_rec, W)`` over runs; censored runs count as W.

    This is the restricted mean recovery time when every run was observed for the whole window,
    which is checked. Dropping censored runs instead would bias recovery times downwards.
    """
    if not gaps or not all(g.window_complete and np.isclose(g.window, window) for g in gaps):
        raise ValueError("needs at least one run, each observed for the whole window")
    return float(np.mean([window if g.censored else min(g.t_rec, window) for g in gaps]))
