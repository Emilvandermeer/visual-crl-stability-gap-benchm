"""Frozen-shift evaluation: env factory, common random numbers and batched greedy rollouts."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import gymnasium as gym
import numpy as np

from stabgap.config import load_task_config
from stabgap.envs import make_base_env
from stabgap.wrappers import ActionRepeat, ShiftWrapper

# A policy maps a batch of observations (n, ...) to a batch of actions (n, ...).
Policy = Callable[[np.ndarray], np.ndarray]

_EVAL_SEED_BASE = 1_000_000


def fixed_eval_seeds(n: int, stream: int = 0) -> list[int]:
    """The same ``n`` reset seeds at every evaluation point (common random numbers).

    ``stream`` selects disjoint blocks: 0 is for reported results, 1 for model selection.
    """
    if n > 100_000:
        raise ValueError("at most 100000 seeds per stream")
    return [_EVAL_SEED_BASE + 100_000 * stream + i for i in range(n)]


def make_eval_env(
    task: str, shift_type: str, m: float, lam: float = 1.0, seed: int = 0, **kwargs
) -> ShiftWrapper:
    """Fresh env with lambda frozen at ``lam``: it never drifts nor touches a training clock.

    ``kwargs`` go to :class:`ShiftWrapper`. With ``observation='state'`` nothing is rendered.
    """
    cfg = load_task_config(task)
    state_only = kwargs.get("observation") == "state"
    env = make_base_env(task, kwargs.pop("palette", None), None if state_only else "rgb_array")
    if cfg["action_repeat"] > 1:
        env = ActionRepeat(env, cfg["action_repeat"])
    kwargs.setdefault("frame_size", tuple(cfg["frame_size"]))
    return ShiftWrapper(env, shift_type, m, frozen_lambda=lam, seed=seed, **kwargs)


class _FrameStacker:
    """Channel-last stacking with the same convention as SB3's VecFrameStack (zero padding)."""

    def __init__(self, n: int):
        self.n = n
        self.stack: np.ndarray | None = None

    def reset(self, frame: np.ndarray) -> np.ndarray:
        self.stack = np.zeros((*frame.shape[:2], frame.shape[2] * self.n), frame.dtype)
        return self.push(frame)

    def push(self, frame: np.ndarray) -> np.ndarray:
        c = frame.shape[2]
        self.stack = np.concatenate([self.stack[..., c:], frame], axis=-1)
        return self.stack


def evaluate_policy(
    policy: Policy,
    make_env: Callable[[float], gym.Env],
    lam: float,
    seeds: Sequence[int],
    frame_stack: int = 3,
) -> np.ndarray:
    """Undiscounted return of one episode per reset seed, shape (len(seeds),).

    One env per seed runs in lockstep so that the policy sees batches. ``make_env(lam)`` must
    return a fresh env. Nothing here touches replay buffers or global RNG state; the policy must be
    greedy (see :class:`SB3Policy`) or own its generator. Image observations are stacked
    ``frame_stack`` deep; vector observations are passed through.
    """
    envs = [make_env(lam) for _ in seeds]
    try:
        image = len(envs[0].observation_space.shape) == 3
        stackers = [_FrameStacker(frame_stack) for _ in envs] if image else None
        first = [env.reset(seed=int(s))[0] for env, s in zip(envs, seeds, strict=True)]
        obs = [stackers[i].reset(o) for i, o in enumerate(first)] if image else first
        returns = np.zeros(len(envs))
        active = list(range(len(envs)))
        while active:
            actions = policy(np.stack([obs[i] for i in active]))
            still = []
            for i, action in zip(active, actions, strict=True):
                o, r, terminated, truncated, _ = envs[i].step(action)
                returns[i] += r
                obs[i] = stackers[i].push(o) if image else o
                if not (terminated or truncated):
                    still.append(i)
            active = still
        return returns
    finally:
        for env in envs:
            env.unwrapped.render_mode = None  # skip pygame.quit(), which is process-global
            env.close()


class SB3Policy:
    """Greedy batched policy from an SB3 model, run in eval mode; the train mode is restored."""

    def __init__(self, model):
        self.model = model

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        was_training = self.model.policy.training
        try:
            return self.model.predict(obs, deterministic=True)[0]
        finally:
            self.model.policy.set_training_mode(was_training)


class RandomPolicy:
    """Uniformly random actions from an independent generator."""

    def __init__(self, n_actions: int, seed: int = 0):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.integers(self.n_actions, size=len(obs))
