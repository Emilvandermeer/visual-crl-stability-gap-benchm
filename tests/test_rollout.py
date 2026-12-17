import numpy as np
import pytest
import torch
from stable_baselines3.common.buffers import NStepReplayBuffer, ReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

from stabgap.calibration.frame_buffer import FrameStackReplayBuffer
from stabgap.envs import make_base_env
from stabgap.evaluation.rollout import (
    RandomPolicy,
    evaluate_policy,
    fixed_eval_seeds,
    make_eval_env,
)
from stabgap.wrappers import PixelObs


def test_fixed_seeds_are_reproducible_and_streams_disjoint():
    assert fixed_eval_seeds(5) == fixed_eval_seeds(5)
    assert not set(fixed_eval_seeds(100)) & set(fixed_eval_seeds(100, stream=1))


def test_evaluation_is_deterministic_and_leaves_global_rng_alone():
    np.random.seed(0)  # noqa: NPY002
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    torch_before = torch.get_rng_state()

    def run():
        return evaluate_policy(
            RandomPolicy(2),
            lambda lam: make_eval_env("cartpole", "lighting", 1.0, lam),
            1.0,
            fixed_eval_seeds(4),
        )

    np.testing.assert_array_equal(run(), run())
    np.testing.assert_array_equal(np.random.get_state()[1], before)  # noqa: NPY002
    assert torch.equal(torch.get_rng_state(), torch_before)


def test_stacking_matches_vec_frame_stack():
    seen = []

    def policy(obs):
        seen.append(obs[0].copy())
        return np.array([len(seen) % 2])

    evaluate_policy(policy, lambda lam: make_eval_env("cartpole", "camera", 1.0, lam), 1.0, [7])
    venv = VecFrameStack(DummyVecEnv([lambda: make_eval_env("cartpole", "camera", 1.0)]), 3)
    venv.seed(7)
    obs = venv.reset()
    for i, stacked in enumerate(seen):
        np.testing.assert_array_equal(obs[0], stacked)
        obs = venv.step([(i + 1) % 2])[0]


@pytest.mark.parametrize("n_steps", [1, 5])
def test_frame_buffer_matches_sb3_buffer(n_steps):
    """After wrap-around, every sampleable slot must equal SB3's full-stack storage."""
    venv = DummyVecEnv([lambda: PixelObs(make_base_env("cartpole"))])
    venv = VecTransposeImage(VecFrameStack(venv, 3))
    size, spaces = 64, (venv.observation_space, venv.action_space)
    if n_steps == 1:
        ref = ReplayBuffer(size, *spaces, device="cpu")
    else:
        ref = NStepReplayBuffer(size, *spaces, device="cpu", n_steps=n_steps, gamma=0.9)
    ours = FrameStackReplayBuffer(
        size, *spaces, device="cpu", n_stack=3, n_steps=n_steps, gamma=0.9
    )
    rng = np.random.default_rng(0)
    obs = venv.reset()
    for step in range(150):
        action = rng.integers(2, size=1)
        new_obs, _, done, infos = venv.step(action)
        reward = rng.normal(size=1).astype(np.float32)  # CartPole's constant 1 would hide errors
        next_obs = new_obs.copy()
        if done[0]:
            next_obs[0] = infos[0]["terminal_observation"]
            infos[0]["TimeLimit.truncated"] = step % 2 == 0  # exercise both branches
        for buf in (ref, ours):
            buf.add(obs, next_obs, action, reward, done, infos)
        obs = new_obs
        if step in (40, 149):
            lo = 3 if ours.full else 0
            count = size if ours.full else ours.pos
            idx = np.array([(ours.pos * ours.full + k) % size for k in range(lo, count)])
            for a, b in zip(ref._get_samples(idx), ours._get_samples(idx), strict=True):
                if a is not None:
                    np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-5, atol=1e-6)
