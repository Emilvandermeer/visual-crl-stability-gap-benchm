import numpy as np
import pytest
from conftest import rollout_states

from stabgap.config import load_task_config
from stabgap.envs import make_base_env
from stabgap.shifts.physics import PhysicsAdapter, make_adapter, scale_params
from stabgap.wrappers import ShiftWrapper


def physics_env(task, m, **kwargs):
    env = make_base_env(task, render_mode=None)
    return ShiftWrapper(env, "physics", m, observation="state", **kwargs)


def test_zero_delta_reproduces_stock(task):
    ref = rollout_states(make_base_env(task, render_mode=None))
    out = rollout_states(physics_env(task, 0.0))
    np.testing.assert_array_equal(out[0], ref[0])
    np.testing.assert_array_equal(out[1], ref[1])


def test_every_group_changes_trajectories(task):
    ref = rollout_states(make_base_env(task, render_mode=None))[0]
    for name, group in load_task_config(task)["physics"]["groups"].items():
        kw = {"physics_params": list(group), "physics_signs": list(group.values())}
        out = rollout_states(physics_env(task, 1.0, **kw))[0]
        n = min(len(ref), len(out))
        assert not np.allclose(out[:n], ref[:n]), name


@pytest.mark.parametrize("m", [0.0, 0.3, 1.0])
def test_relative_norm_equals_delta(task, m):
    cfg = load_task_config(task)["physics"]
    adapter = make_adapter(make_base_env(task, render_mode=None))
    keys = list(cfg["default"])
    old = np.array([adapter.defaults[k] for k in keys])
    adapter.apply(m, cfg["delta_max"], cfg["default"])
    new = np.array([adapter.get_params()[k] for k in keys])
    ratio = np.linalg.norm(new - old) / np.linalg.norm(old)
    assert ratio == pytest.approx(m * cfg["delta_max"])
    adapter.reset_to_defaults()
    assert adapter.get_params() == adapter.defaults


def test_scale_params_validates():
    with pytest.raises(ValueError):
        scale_params({"x": 1.0}, {"x": 1}, 1.0)
    with pytest.raises(ValueError):
        scale_params({"x": 1.0}, {"x": 2}, 0.1)


def test_cartpole_derived_constants():
    env = make_base_env("cartpole", render_mode=None)
    make_adapter(env).set_params({"masscart": 2.0, "masspole": 0.3, "length": 0.7})
    u = env.unwrapped
    assert u.total_mass == pytest.approx(2.3)
    assert u.polemass_length == pytest.approx(0.21)


def test_acrobot_centre_of_mass_follows_length():
    env = make_base_env("acrobot", render_mode=None)
    make_adapter(env).set_params({"LINK_LENGTH_1": 1.5})
    assert env.unwrapped.LINK_COM_POS_1 == pytest.approx(0.75)
    assert env.unwrapped.LINK_COM_POS_2 == pytest.approx(0.5)


def test_physics_shift_leaves_picture_unchanged(task):
    """Same state, different physics: the rendered frame must be identical."""
    frames = []
    for m in (0.0, 1.0):
        env = make_base_env(task)
        cfg = load_task_config(task)["physics"]
        if task == "lunarlander":  # its state lives in the Box2D world, which reset() rebuilds
            make_adapter(env).apply(m, cfg["delta_max"], cfg["default"])
            env.unwrapped.step = lambda action: (None, 0.0, False, False, {})
            env.reset(seed=0)
        else:
            env.reset(seed=0)
            make_adapter(env).apply(m, cfg["delta_max"], cfg["default"])
        frames.append(env.render())
    np.testing.assert_array_equal(frames[0], frames[1])


def test_missing_parameter_fails_loudly():
    class Broken(PhysicsAdapter):
        params = ("gravity", "joint_damping")

    with pytest.raises(AttributeError, match="joint_damping"):
        Broken(make_base_env("acrobot", render_mode=None))


def test_unknown_parameter_rejected(task):
    with pytest.raises(KeyError):
        physics_env(task, 1.0, physics_params=["nope"], physics_signs=[1])


def test_lander_engine_constants_are_restored(task):
    if task != "lunarlander":
        pytest.skip("LunarLander only")
    from gymnasium.envs.box2d import lunar_lander as ll

    before = ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER
    stock = make_base_env(task, render_mode=None)
    ref = rollout_states(stock)[0]
    rollout_states(physics_env(task, 1.0))
    assert (ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER) == before
    np.testing.assert_array_equal(rollout_states(stock)[0], ref)


def test_lander_wind_is_additive_and_off_at_zero(task):
    if task != "lunarlander":
        pytest.skip("LunarLander only")
    for m, power in [(0.0, None), (0.4, 6.0)]:
        env = physics_env(task, m, physics_params=["wind_power", "turbulence_power"])
        env.reset(seed=0)
        assert env.unwrapped.enable_wind == (m > 0)
        if power:
            assert env.unwrapped.wind_power == pytest.approx(power)
