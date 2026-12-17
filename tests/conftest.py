import numpy as np
import pytest

from stabgap.envs import available_tasks, make_base_env

ALL_TASKS = ["cartpole", "acrobot", "lunarlander"]


@pytest.fixture(params=ALL_TASKS)
def task(request):
    if request.param not in available_tasks():
        pytest.skip("LunarLander skipped: Box2D is not installed (install swig, then `uv sync`)")
    return request.param


def rollout_states(env, seed=0, n=120, action_seed=0, render=False):
    """State observations, rewards and end flag under a fixed seed and random action sequence."""
    rng = np.random.default_rng(action_seed)
    obs, _ = env.reset(seed=seed)
    states, rewards = [obs], []
    for _ in range(n):
        obs, r, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        if render:
            env.render()
        states.append(obs)
        rewards.append(r)
        if terminated or truncated:
            break
    return np.array(states), np.array(rewards)


def sample_frame(task, with_mask=True, size=None, steps=8, palette=None):
    env = make_base_env(task, palette)
    env.reset(seed=0)
    for i in range(steps):
        env.step(i % 2)
    return env.unwrapped.render_frame(size, with_mask)
