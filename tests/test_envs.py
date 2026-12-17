import cv2
import gymnasium as gym
import numpy as np
import pytest
from conftest import rollout_states

from stabgap.config import load_task_config
from stabgap.envs import make_base_env, max_episode_steps
from stabgap.shifts.pixel import hue


def stock_env(task):
    return gym.make(load_task_config(task)["env_id"])


@pytest.mark.parametrize("palette", ["stock", "saturated"])
def test_palette_env_physics_identical_to_stock(task, palette):
    for seed in range(3):
        ref_s, ref_r = rollout_states(stock_env(task), seed, n=300, action_seed=seed)
        env = make_base_env(task, palette)
        s, r = rollout_states(env, seed, n=300, action_seed=seed, render=True)
        np.testing.assert_array_equal(s, ref_s)
        np.testing.assert_array_equal(r, ref_r)


def test_headless_env_matches_rendered_env(task):
    a = rollout_states(make_base_env(task, render_mode=None))[0]
    b = rollout_states(make_base_env(task), render=True)[0]
    np.testing.assert_array_equal(a, b)


def test_time_limit_comes_from_registry(task):
    assert max_episode_steps(task) == {"cartpole": 500, "acrobot": 500, "lunarlander": 1000}[task]


def test_stock_palette_reproduces_gymnasium_frames(task):
    ref = gym.make(load_task_config(task)["env_id"], render_mode="rgb_array")
    env = make_base_env(task, "stock")
    ref.reset(seed=1)
    env.reset(seed=1)
    np.testing.assert_array_equal(env.render(), ref.render())


def test_recoloured_geometry_matches_stock(task):
    """Foreground masks derived from the stock render and from our drawing code must agree."""
    stock, ours = make_base_env(task, "stock"), make_base_env(task, "saturated")
    for env in (stock, ours):
        env.reset(seed=2)
        for i in range(8):
            env.step(i % 2)
    s, o = stock.unwrapped.render_frame(), ours.unwrapped.render_frame()
    fg_s = (s.rgb != np.array(s.background_rgb)).any(axis=2)
    fg_o = (o.rgb != np.array(o.background_rgb)).any(axis=2)
    assert (fg_s != fg_o).mean() < 0.005


def test_render_frame_is_area_resized_render(task):
    """The block-sparse resize must be bit-identical to a full cv2.INTER_AREA resize."""
    env = make_base_env(task)
    u = env.unwrapped
    for episode in range(8):
        env.reset(seed=episode)
        for i in range(20):
            env.step((i // (1 + episode)) % 2)
            palette = (u.palette, u._mask_palette)[i % 2]
            for size in [(84, 84), (64, 64), (96, 128)]:
                fast = u._raster_resized(palette, size)
                full = cv2.resize(u._raster(palette), size[::-1], interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(fast[..., :3], full[..., :3])
    env.reset(seed=0)
    expected = cv2.resize(env.render(), (84, 84), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(u.render_frame((84, 84)).rgb, expected)


def test_hue_is_weak_on_stock_and_strong_on_saturated(task):
    change = {}
    for palette in ("stock", "saturated"):
        env = make_base_env(task, palette)
        env.reset(seed=0)
        frame = env.render()
        shifted = hue(frame, 1.0, max_angle_deg=180.0)
        change[palette] = np.abs(shifted.astype(int) - frame).mean()
    assert change["saturated"] > 50
    assert change["stock"] < 10


def test_mask_is_exact_coverage(task):
    env = make_base_env(task)
    env.reset(seed=0)
    f = env.unwrapped.render_frame(None, with_mask=True)
    assert f.mask.min() == 0.0 and f.mask.max() == 1.0
    # Anti-aliased blending of near-zero coverage may round by one level.
    plain = f.rgb[f.mask == 0].astype(int) - np.array(f.background_rgb)
    assert np.abs(plain).max() <= 1
