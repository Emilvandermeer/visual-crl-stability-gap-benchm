"""Base-environment factory."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import TimeLimit

import stabgap  # noqa: F401 - sets SDL_VIDEODRIVER before pygame is imported
from stabgap.config import load_task_config, task_names


class Box2DUnavailableError(ImportError):
    """Raised when LunarLander is requested but Box2D is not installed."""


def has_box2d() -> bool:
    """Whether LunarLander can be used in this installation."""
    try:
        import Box2D  # noqa: F401
    except ImportError:
        return False
    return True


def available_tasks() -> list[str]:
    """Configured tasks that can run here (drops LunarLander without Box2D)."""
    return [t for t in task_names() if t != "lunarlander" or has_box2d()]


def max_episode_steps(task: str) -> int:
    """Episode cap in env steps, read from the installed Gymnasium registry."""
    return gym.spec(load_task_config(task)["env_id"]).max_episode_steps


def make_base_env(
    task: str, palette: str | None = None, render_mode: str | None = "rgb_array"
) -> gym.Env:
    """Unshifted env with the stock observation space, physics, rewards and time limit.

    Args:
        task: ``'cartpole'``, ``'acrobot'`` or ``'lunarlander'``.
        palette: ``'saturated'`` or ``'stock'``; None uses the task config.
        render_mode: ``'rgb_array'``, or None for fast state-only stepping.
    """
    palette = palette or load_task_config(task)["palette"]
    if task == "cartpole":
        from stabgap.envs.cartpole import ColorCartPoleEnv as cls
    elif task == "acrobot":
        from stabgap.envs.acrobot import ColorAcrobotEnv as cls
    elif task == "lunarlander":
        if not has_box2d():
            raise Box2DUnavailableError(
                "LunarLander needs Box2D: install swig, then `uv sync` (see README)."
            )
        from stabgap.envs.lunarlander import ColorLunarLanderEnv as cls
    else:
        raise KeyError(f"unknown task {task!r}; choose from {task_names()}")
    return TimeLimit(cls(render_mode=render_mode, palette=palette), max_episode_steps(task))
