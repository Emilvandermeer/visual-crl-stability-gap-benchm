"""Transition schedules lambda(t) in [0, 1]."""

from __future__ import annotations

SCHEDULES = ("abrupt", "linear_drift")


def horizon_env_steps(horizon_updates: float, utd: float) -> float:
    """Convert a drift horizon in gradient updates to env steps: ``H_env = H / utd``.

    ``utd`` is the update-to-data ratio (gradient updates per env step).
    """
    if utd <= 0:
        raise ValueError(f"utd must be positive, got {utd}")
    return horizon_updates / utd


def schedule_lambda(
    kind: str, t: float, switch_step: float, horizon: float = 0, utd: float = 1.0
) -> float:
    """Schedule value at env step ``t``.

    * ``abrupt``: 1 if ``t >= switch_step`` else 0 (``horizon`` is ignored).
    * ``linear_drift``: ramps from 0 at ``switch_step`` to 1 after ``horizon / utd`` env steps.
      A zero horizon is identical to ``abrupt``.
    """
    if kind not in SCHEDULES:
        raise ValueError(f"unknown schedule {kind!r}; choose from {SCHEDULES}")
    if kind == "abrupt" or horizon == 0:
        return float(t >= switch_step)
    return float(min(max((t - switch_step) / horizon_env_steps(horizon, utd), 0.0), 1.0))
