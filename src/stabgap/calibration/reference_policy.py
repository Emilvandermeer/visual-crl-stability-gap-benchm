"""Training and checkpoint caching of reference policies on the unshifted task (m = 0)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from stabgap.calibration.frame_buffer import FrameStackReplayBuffer
from stabgap.config import config_hash, load_task_config, provenance, seed_everything
from stabgap.envs import make_base_env
from stabgap.evaluation.rollout import (
    RandomPolicy,
    SB3Policy,
    evaluate_policy,
    fixed_eval_seeds,
    make_eval_env,
)
from stabgap.wrappers import ActionRepeat, PixelObs

OBSERVATIONS = ("state", "pixels")


def auto_device() -> str:
    """Best available torch device: cuda, then mps, then cpu."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_unshifted_eval_env(task: str, observation: str):
    """Evaluation env at m = 0 with the given observation mode."""
    return make_eval_env(task, "physics", 0.0, observation=observation)


class GoalReward(gym.Wrapper):
    """Training-only reward for pure time-to-goal tasks: 1 on termination, 0 otherwise.

    For a reward of -1 per step until the goal at step T, the discounted return is
    ``-(1 - g^T) / (1 - g)``, an increasing affine function of ``g^T``, which is the return under
    this reward (up to the constant of the last step). Both therefore rank policies the same way
    when time limits are bootstrapped, as here. The difference is numerical: values start near
    their baseline of 0 instead of drifting together to ``-1 / (1 - g)``, a drift that made the
    pixel Q-network collapse to one constant. Evaluation always uses the original reward.
    """

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        return obs, float(terminated), terminated, truncated, info


TRAINING_REWARDS = ("env", "goal")


def make_training_env(task: str, observation: str, training_reward: str = "env"):
    """Unshifted SB3 vec env; pixel observations are stacked over ``frame_stack`` frames."""
    if training_reward not in TRAINING_REWARDS:
        raise ValueError(f"training_reward must be one of {TRAINING_REWARDS}")
    cfg = load_task_config(task)

    def build():
        env = make_base_env(task, render_mode=None if observation == "state" else "rgb_array")
        if cfg["action_repeat"] > 1:
            env = ActionRepeat(env, cfg["action_repeat"])
        if observation == "pixels":
            env = PixelObs(env, tuple(cfg["frame_size"]))
        env = Monitor(env)
        return GoalReward(env) if training_reward == "goal" else env

    venv = DummyVecEnv([build])
    return VecFrameStack(venv, cfg["frame_stack"]) if observation == "pixels" else venv


def environment_fingerprint(task: str) -> dict[str, Any]:
    """The part of the task config that affects the unshifted task (cache key)."""
    cfg = load_task_config(task)
    return {k: cfg[k] for k in ("env_id", "frame_size", "frame_stack", "action_repeat", "palette")}


class _SelectionCallback(BaseCallback):
    """Periodic greedy evaluation: keeps the best checkpoint and stops after ``patience`` hits."""

    def __init__(self, task, observation, path, stop_return, eval_every, n_episodes, stop_patience):
        super().__init__()
        self.path = path
        self.stop_return = stop_return
        self.eval_every, self.patience = eval_every, stop_patience
        self.seeds = fixed_eval_seeds(n_episodes, stream=1)
        self.frame_stack = load_task_config(task)["frame_stack"]
        self.make_env = lambda lam: make_unshifted_eval_env(task, observation)
        self.history: list[tuple[int, float]] = []
        self.tag = path.stem
        self.best, self.hits, self.eval_seconds = -np.inf, 0, 0.0

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_every:
            return True
        start = time.perf_counter()
        score = float(
            evaluate_policy(
                SB3Policy(self.model), self.make_env, 0.0, self.seeds, self.frame_stack
            ).mean()
        )
        self.eval_seconds += time.perf_counter() - start
        self.history.append((self.num_timesteps, score))
        print(
            f"    {self.tag}  step {self.num_timesteps:>7d}  selection return {score:8.1f}",
            flush=True,
        )
        if score >= self.best:  # on ties prefer the later, better-trained checkpoint
            self.best = score
            self.model.save(self.path)
        self.hits = self.hits + 1 if score >= self.stop_return else 0
        return self.hits < self.patience


def reference_config(
    task: str, observation: str, calib: dict[str, Any], budget: int | None = None
) -> dict[str, Any]:
    """Everything that determines a reference policy except its seed."""
    spec = copy.deepcopy(calib["reference"][task][observation])
    if budget is not None:
        spec["total_steps"] = budget
    return {
        "task": task,
        "observation": observation,
        "env": environment_fingerprint(task),
        "selection": calib["selection"],
        **spec,
    }


def checkpoint_path(cfg: dict[str, Any], seed: int, out: Path) -> Path:
    """``<out>/checkpoints/<task>_<obs>_<config hash>_s<seed>.zip``."""
    name = f"{cfg['task']}_{cfg['observation']}_{config_hash(cfg)}_s{seed}"
    return out / "checkpoints" / f"{name}.zip"


def train_reference(cfg: dict[str, Any], seed: int, out: Path) -> tuple[Path, dict[str, Any]]:
    """Train one DQN reference policy, or return the cached checkpoint.

    Returns the checkpoint path and its metadata (steps, wall time, selection curve).
    """
    path = checkpoint_path(cfg, seed, out)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        return path, json.loads(meta_path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)

    task, observation = cfg["task"], cfg["observation"]
    # Small MLPs train faster on the CPU.
    device = auto_device() if observation == "pixels" else "cpu"
    print(f"  training {task}/{observation} seed {seed} on {device}", flush=True)
    seed_everything(seed)
    env = make_training_env(task, observation, cfg.get("training_reward", "env"))
    kwargs = dict(cfg["dqn"])
    if isinstance(kwargs["learning_rate"], dict):  # {start, end}: linear decay over the budget
        lr = kwargs["learning_rate"]
        kwargs["learning_rate"] = LinearSchedule(lr["start"], lr["end"], end_fraction=1.0)
    if observation == "pixels":
        kwargs["replay_buffer_class"] = FrameStackReplayBuffer
        # SB3 ignores n_steps when a buffer class is given, so the buffer gets it directly.
        kwargs["replay_buffer_kwargs"] = {
            "n_stack": cfg["env"]["frame_stack"],
            "n_steps": kwargs.pop("n_steps", 1),
            "gamma": kwargs["gamma"],
        }
    model = DQN(env=env, seed=seed, device=device, **kwargs)
    callback = _SelectionCallback(task, observation, path, cfg["stop_return"], **cfg["selection"])
    start = time.perf_counter()
    model.learn(cfg["total_steps"], callback=callback)
    seconds = time.perf_counter() - start
    env.close()
    if not path.exists():  # budget shorter than one selection interval
        model.save(path)
    meta = {
        "seed": seed,
        "steps": int(model.num_timesteps),
        "stopped_early": callback.hits >= callback.patience,
        "train_seconds": round(seconds, 1),
        "selection_seconds": round(callback.eval_seconds, 1),
        "best_selection_return": float(callback.best),
        "history": callback.history,
        **provenance(cfg),
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return path, meta


def load_policy(path: Path, device: str = "cpu") -> SB3Policy:
    """Greedy policy from a checkpoint; the replay buffer is not allocated."""
    model = DQN.load(path, device=device, custom_objects={"buffer_size": 1})
    return SB3Policy(model)


def random_return(task: str, n_episodes: int, out: Path) -> float:
    """Mean return R_rand of the uniformly random policy on the unshifted task (cached)."""
    key = {"env_id": load_task_config(task)["env_id"], "n_episodes": n_episodes}
    key["action_repeat"] = load_task_config(task)["action_repeat"]
    path = out / "cache" / f"random_return_{task}_{config_hash(key)}.json"
    if path.exists():
        return json.loads(path.read_text())["mean"]
    n_actions = int(make_base_env(task, render_mode=None).action_space.n)
    returns = evaluate_policy(
        RandomPolicy(n_actions, seed=0),
        lambda lam: make_unshifted_eval_env(task, "state"),
        0.0,
        fixed_eval_seeds(n_episodes),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"mean": float(returns.mean()), "std": float(returns.std(ddof=1)), **provenance(key)}
    path.write_text(json.dumps(result, indent=1))
    return result["mean"]
