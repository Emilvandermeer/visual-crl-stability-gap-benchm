"""Pixel observation, action repeat and shift wrappers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from stabgap.config import load_task_config
from stabgap.envs.rendering import Frame, resize
from stabgap.shifts.physics import make_adapter
from stabgap.shifts.pixel import PIXEL_SHIFTS, apply_pixel_shift
from stabgap.shifts.schedule import SCHEDULES, schedule_lambda

SHIFT_TYPES = (*PIXEL_SHIFTS, "physics")


def _grab(env: gym.Env, size: tuple[int, int], with_mask: bool = False) -> Frame:
    base = env.unwrapped
    if hasattr(base, "render_frame"):
        return base.render_frame(size, with_mask)
    if with_mask:
        raise TypeError("the background shift needs an env with render_frame()")
    return Frame(resize(env.render(), size), (0, 0, 0))


def _pixel_space(size: tuple[int, int]) -> gym.spaces.Box:
    return gym.spaces.Box(0, 255, (*size, 3), np.uint8)


class ActionRepeat(gym.Wrapper):
    """Repeat each action ``n`` env steps, summing rewards. Apply it below the pixel wrapper."""

    def __init__(self, env: gym.Env, n: int):
        super().__init__(env)
        self.n = n

    def step(self, action):
        total = 0.0
        for _ in range(self.n):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


class PixelObs(gym.Wrapper):
    """Replace the state observation by the unshifted uint8 (H, W, 3) rendered frame."""

    def __init__(self, env: gym.Env, frame_size: tuple[int, int] = (84, 84)):
        super().__init__(env)
        self.frame_size = tuple(frame_size)
        self.observation_space = _pixel_space(self.frame_size)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return _grab(self.env, self.frame_size).rgb, info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return _grab(self.env, self.frame_size).rgb, reward, terminated, truncated, info


class ShiftWrapper(gym.Wrapper):
    """Apply one observation or physics shift with effective strength ``a = lambda(t) * m``.

    ``lambda`` is sampled once per episode, at ``reset()``, from the wrapper's clock, so nothing
    changes mid-episode. Observations are single uint8 (H, W, 3) frames; stack frames downstream.
    ``info["shift"]`` holds ``{type, lam, magnitude, a}`` after every reset and step.

    Args:
        env: base env from ``make_base_env``.
        shift_type: one of ``SHIFT_TYPES``.
        shift_magnitude: m in [0, 1].
        transition_schedule: ``'abrupt'`` or ``'linear_drift'``.
        horizon: drift length H in *gradient updates* (linear_drift only).
        switch_step: env step at which the transition starts.
        utd: gradient updates per env step; the drift lasts ``horizon / utd`` env steps.
        frame_size: (height, width) in pixels.
        seed: fixes textures, permutations and noise.
        frozen_lambda: if set, lambda is constant and the clock never advances (evaluation).
        physics_params: parameters to scale; None uses the task config's default set.
        physics_signs: +1/-1 per entry of ``physics_params``; None uses the configured signs.
        shift_params: range overrides for the chosen pixel shift (see ``configs/tasks.yaml``).
        observation: ``'pixels'``, or ``'state'`` to pass the true state vector through without
            rendering (physics shifts only).
    """

    def __init__(
        self,
        env: gym.Env,
        shift_type: str,
        shift_magnitude: float,
        transition_schedule: str = "abrupt",
        horizon: int = 0,
        switch_step: int = 0,
        utd: float = 1.0,
        frame_size: tuple[int, int] = (84, 84),
        seed: int = 0,
        frozen_lambda: float | None = None,
        physics_params: Sequence[str] | None = None,
        physics_signs: Sequence[int] | None = None,
        shift_params: Mapping[str, Any] | None = None,
        observation: str = "pixels",
    ):
        super().__init__(env)
        if shift_type not in SHIFT_TYPES:
            raise ValueError(f"unknown shift_type {shift_type!r}; choose from {SHIFT_TYPES}")
        if not 0.0 <= shift_magnitude <= 1.0:
            raise ValueError(f"shift_magnitude must be in [0, 1], got {shift_magnitude}")
        if transition_schedule not in SCHEDULES:
            raise ValueError(f"unknown transition_schedule {transition_schedule!r}")
        if utd <= 0 or horizon < 0:
            raise ValueError("utd must be positive and horizon non-negative")
        if frozen_lambda is not None and not 0.0 <= frozen_lambda <= 1.0:
            raise ValueError(f"frozen_lambda must be in [0, 1], got {frozen_lambda}")
        if observation not in ("pixels", "state"):
            raise ValueError(f"observation must be 'pixels' or 'state', got {observation!r}")
        if observation == "state" and shift_type != "physics":
            raise ValueError("observation='state' supports physics shifts only")
        if shift_type != "physics" and (physics_params or physics_signs):
            raise ValueError("physics_params / physics_signs need shift_type='physics'")

        self.shift_type = shift_type
        self.shift_magnitude = float(shift_magnitude)
        self.transition_schedule = transition_schedule
        self.horizon = horizon
        self.switch_step = switch_step
        self.utd = utd
        self.frame_size = tuple(frame_size)
        self.shift_seed = int(seed)
        self.frozen_lambda = frozen_lambda
        self.observation = observation

        cfg = load_task_config(env.unwrapped.task_name)
        if shift_type == "physics":
            self._physics_cfg = cfg["physics"]
            self.physics_signs = self._resolve_signs(physics_params, physics_signs)
            self._adapter = make_adapter(env)
            self._apply_physics(0.0)  # fails early on unknown parameters
        else:
            self._pixel_params = {**cfg["shifts"][shift_type], **(shift_params or {})}
        if observation == "pixels":
            self.observation_space = _pixel_space(self.frame_size)

        self._clock = 0
        self._lam = 0.0
        self._episode = -1
        self._t = 0  # step within the episode; drives the background video
        self._noise_rng = np.random.default_rng(self.shift_seed)
        self._last_frame: np.ndarray | None = None

    def _resolve_signs(self, params, signs) -> dict[str, int]:
        configured: dict[str, int] = dict(self._physics_cfg["default"])
        for group in self._physics_cfg["groups"].values():
            for k, s in group.items():
                configured.setdefault(k, s)
        if params is None:
            if signs is not None:
                raise ValueError("physics_signs requires physics_params")
            return dict(self._physics_cfg["default"])
        if signs is None:
            missing = [p for p in params if p not in configured]
            if missing:
                raise KeyError(f"no configured sign for {missing}; pass physics_signs")
            return {p: configured[p] for p in params}
        return dict(zip(params, signs, strict=True))

    def _apply_physics(self, a: float) -> None:
        self._adapter.apply(
            a,
            self._physics_cfg["delta_max"],
            self.physics_signs,
            self._physics_cfg.get("additive"),
        )

    # ------------------------------------------------------------------------------- clock
    @property
    def clock(self) -> int:
        """Env-step counter driving the schedule."""
        return self._clock

    def set_clock(self, t: int) -> None:
        """Sync the clock to the agent's global env step; takes effect at the next reset."""
        self._clock = int(t)

    def current_lambda(self) -> float:
        """Schedule value at the current clock (or the frozen value)."""
        if self.frozen_lambda is not None:
            return float(self.frozen_lambda)
        return schedule_lambda(
            self.transition_schedule, self._clock, self.switch_step, self.horizon, self.utd
        )

    @property
    def effective_strength(self) -> float:
        """``a = lambda * m`` of the running episode."""
        return self._lam * self.shift_magnitude

    # --------------------------------------------------------------------------------- env
    def _shift_info(self) -> dict[str, Any]:
        return {
            "type": self.shift_type,
            "lam": self._lam,
            "magnitude": self.shift_magnitude,
            "a": self.effective_strength,
        }

    def _observe(self, state: np.ndarray) -> np.ndarray:
        if self.observation == "state":
            return state
        a = self.effective_strength
        needs_mask = self.shift_type == "background" and a > 0
        frame = _grab(self.env, self.frame_size, needs_mask)
        rgb = frame.rgb
        if self.shift_type != "physics" and a > 0:
            rgb = apply_pixel_shift(
                self.shift_type,
                rgb,
                a,
                params=self._pixel_params,
                seed=self.shift_seed,
                noise_rng=self._noise_rng,
                mask=frame.mask,
                background_rgb=frame.background_rgb,
                t=self._t,
            )
        self._last_frame = rgb
        return rgb

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._lam = self.current_lambda()
        self._episode += 1
        self._t = 0
        # Noise depends on the reset seed when there is one, so common random numbers across
        # evaluation points also cover the noise.
        key = [self.shift_seed, 0, self._episode] if seed is None else [self.shift_seed, 1, seed]
        self._noise_rng = np.random.default_rng(key)
        if self.shift_type == "physics":
            self._apply_physics(self.effective_strength)
        state, info = self.env.reset(seed=seed, options=options)
        return self._observe(state), {**info, "shift": self._shift_info()}

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        if self.frozen_lambda is None:
            self._clock += 1
        obs = self._observe(state)
        return obs, reward, terminated, truncated, {**info, "shift": self._shift_info()}

    def render(self):
        """The most recent agent frame (shifted); state mode renders the base env."""
        return self.env.render() if self._last_frame is None else self._last_frame
