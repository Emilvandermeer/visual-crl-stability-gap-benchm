import numpy as np
import pytest
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from stabgap.envs import make_base_env
from stabgap.evaluation.rollout import make_eval_env
from stabgap.shifts.schedule import horizon_env_steps, schedule_lambda
from stabgap.wrappers import SHIFT_TYPES, ActionRepeat, PixelObs, ShiftWrapper


def wrapped(task, shift="observation_hue", m=1.0, **kwargs):
    return ShiftWrapper(make_base_env(task), shift, m, **kwargs)


def test_abrupt_schedule():
    assert [schedule_lambda("abrupt", t, 10) for t in (0, 9, 10, 11)] == [0, 0, 1, 1]


def test_linear_drift_schedule_with_utd():
    assert horizon_env_steps(100, 0.25) == 400
    lam = [schedule_lambda("linear_drift", t, 50, 100, 0.25) for t in (0, 50, 150, 250, 450, 999)]
    np.testing.assert_allclose(lam, [0, 0, 0.25, 0.5, 1, 1])
    lam = [schedule_lambda("linear_drift", t, 50, 100, 2.0) for t in (50, 75, 100)]
    np.testing.assert_allclose(lam, [0, 0.5, 1])


def test_zero_horizon_drift_is_abrupt():
    for t in (9, 10, 11):
        assert schedule_lambda("linear_drift", t, 10, 0) == schedule_lambda("abrupt", t, 10)


def test_lambda_is_fixed_within_episode_and_resampled_at_reset():
    env = wrapped("acrobot", transition_schedule="linear_drift", horizon=100, m=0.5)
    _, info = env.reset(seed=0)
    assert info["shift"] == {"type": "observation_hue", "lam": 0.0, "magnitude": 0.5, "a": 0.0}
    for _ in range(40):
        info = env.step(0)[4]
        assert info["shift"]["lam"] == 0.0
    info = env.reset()[1]
    assert info["shift"]["lam"] == pytest.approx(0.4)
    assert info["shift"]["a"] == pytest.approx(0.2)


def test_set_clock():
    env = wrapped("acrobot", switch_step=1000)
    assert env.reset()[1]["shift"]["lam"] == 0.0
    env.set_clock(1000)
    assert env.step(0)[4]["shift"]["lam"] == 0.0  # not mid-episode
    assert env.reset()[1]["shift"]["lam"] == 1.0


def test_frozen_lambda_never_advances_clock():
    env = wrapped("acrobot", frozen_lambda=0.3, switch_step=2)
    for _ in range(2):
        env.reset()
        for _ in range(10):
            info = env.step(0)[4]
    assert env.clock == 0
    assert info["shift"]["lam"] == 0.3


@pytest.mark.parametrize("shift", SHIFT_TYPES)
def test_same_seed_same_episode(task, shift):
    def run():
        env, out = wrapped(task, shift, 0.7, seed=4), []
        out.append(env.reset(seed=11)[0])
        for i in range(12):
            out.append(env.step(i % 2)[0])
        return np.array(out)

    a = run()
    np.testing.assert_array_equal(a, run())
    assert a.shape[1:] == (84, 84, 3) and a.dtype == np.uint8


@pytest.mark.parametrize("shift", SHIFT_TYPES)
def test_zero_strength_equals_unshifted_pixels(task, shift):
    plain, shifted = PixelObs(make_base_env(task)), wrapped(task, shift, 0.0)
    np.testing.assert_array_equal(plain.reset(seed=3)[0], shifted.reset(seed=3)[0])
    for i in range(10):
        a, b = plain.step(i % 2), shifted.step(i % 2)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:4] == b[1:4]


def test_pixel_shift_keeps_rewards_and_termination(task):
    plain, shifted = PixelObs(make_base_env(task)), wrapped(task, "camera", 1.0)
    plain.reset(seed=3), shifted.reset(seed=3)
    for i in range(60):
        a, b = plain.step(i % 2), shifted.step(i % 2)
        assert a[1:4] == b[1:4]
        if a[2] or a[3]:
            break


@pytest.mark.parametrize("shift", ["background", "physics"])
def test_vectorised_frame_stacked_sb3_env(task, shift):
    venv = DummyVecEnv([lambda: wrapped(task, shift, 0.5) for _ in range(2)])
    venv = VecFrameStack(venv, 3)
    assert venv.reset().shape == (2, 84, 84, 9)
    for _ in range(5):
        obs, _, _, infos = venv.step([venv.action_space.sample() for _ in range(2)])
    assert obs.shape == (2, 84, 84, 9) and obs.dtype == np.uint8
    assert infos[0]["shift"]["type"] == shift
    model = DQN("CnnPolicy", venv, buffer_size=10, device="cpu")
    assert model.predict(obs)[0].shape == (2,)


def test_sb3_env_checker(task):
    check_env(wrapped(task, "patch_shuffle", 1.0), warn=False)


def test_action_repeat_sums_rewards():
    env = ActionRepeat(make_base_env("cartpole", render_mode=None), 4)
    env.reset(seed=0)
    assert env.step(0)[1] == 4.0


def test_state_observation_mode():
    env = make_eval_env("cartpole", "physics", 1.0, observation="state")
    assert env.reset(seed=0)[0].shape == (4,)
    with pytest.raises(ValueError):
        make_eval_env("cartpole", "camera", 1.0, observation="state")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shift": "nope"},
        {"m": 1.2},
        {"transition_schedule": "cosine"},
        {"utd": 0},
        {"frozen_lambda": 2.0},
        {"physics_params": ["gravity"]},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        wrapped("cartpole", **kwargs)
