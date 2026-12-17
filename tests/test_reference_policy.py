import numpy as np
import pytest

from stabgap.calibration.reference_policy import make_training_env


def test_goal_reward_is_one_only_at_the_goal():
    venv = make_training_env("acrobot", "state", "goal")
    env = venv.envs[0]
    env.reset(seed=0)
    assert env.step(0)[1] == 0.0
    env.unwrapped.state = np.array([np.pi, 0.0, 0.0, 0.0])  # upright: the tip is above the line
    _, reward, terminated, _, _ = env.step(1)
    assert terminated and reward == 1.0


def test_goal_reward_ranks_like_a_cost_per_step():
    g = 0.99
    steps = np.arange(1, 251)
    cost = -(1 - g**steps) / (1 - g)  # discounted sum of -1 for T steps
    assert np.allclose(g**steps, 1 + (1 - g) * cost)
    assert (np.diff(cost) < 0).all()


def test_unknown_training_reward_is_rejected():
    with pytest.raises(ValueError):
        make_training_env("acrobot", "state", "shaped")
