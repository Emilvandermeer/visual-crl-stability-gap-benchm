import cv2
import numpy as np
import pytest
from conftest import sample_frame

from stabgap.config import load_task_config
from stabgap.envs.palettes import PALETTES
from stabgap.envs.rendering import Frame
from stabgap.shifts.pixel import (
    PIXEL_SHIFTS,
    apply_pixel_shift,
    hue,
    hue_matrix,
    patch_permutation,
    random_rotation_geodesic,
)

SHIFTS = list(PIXEL_SHIFTS)


def apply(shift, frame, a, seed=0, t=3):
    return apply_pixel_shift(
        shift,
        frame.rgb,
        a,
        params=load_task_config("cartpole")["shifts"][shift],
        seed=seed,
        mask=frame.mask,
        background_rgb=frame.background_rgb,
        t=t,
    )


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.7, np.pi])
def test_hue_matrix_is_rotation_fixing_grays(theta):
    r = hue_matrix(theta)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
    np.testing.assert_allclose(r @ np.ones(3), np.ones(3), atol=1e-12)


def test_random_geodesic_endpoints_and_additivity():
    np.testing.assert_allclose(random_rotation_geodesic(0.0, 5), np.eye(3), atol=1e-12)
    half = random_rotation_geodesic(0.5, 5)
    full = random_rotation_geodesic(1.0, 5)
    np.testing.assert_allclose(half @ half, full, atol=1e-12)
    assert np.linalg.det(full) == pytest.approx(1.0)
    assert not np.allclose(full, random_rotation_geodesic(1.0, 6))


def test_hue_is_noop_on_gray_frames():
    gray = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    np.testing.assert_array_equal(hue(gray, 1.0, max_angle_deg=180.0), gray)


def test_saturated_palettes_never_clip_under_hue_rotation():
    for palettes in PALETTES.values():
        pal = palettes["saturated"]
        for color in (pal.background, *pal.roles.values()):
            for theta in np.linspace(0, 2 * np.pi, 73):
                out = hue_matrix(theta) @ np.array(color, float)
                assert out.min() >= -1.0 and out.max() <= 256.0  # within uint8 rounding


@pytest.mark.parametrize("shift", SHIFTS)
def test_zero_strength_is_bit_identical(task, shift):
    frame = sample_frame(task, size=(84, 84))
    out = apply(shift, frame, 0.0)
    np.testing.assert_array_equal(out, frame.rgb)
    assert out is not frame.rgb


@pytest.mark.parametrize("a", [0.25, 1.0])
@pytest.mark.parametrize("shift", SHIFTS)
def test_deterministic_uint8_shape_preserving_and_nontrivial(task, shift, a):
    for size in [(84, 84), None]:
        frame = sample_frame(task, size=size)
        before = frame.rgb.copy()
        one, two = apply(shift, frame, a), apply(shift, frame, a)
        np.testing.assert_array_equal(one, two)
        np.testing.assert_array_equal(frame.rgb, before)  # inputs are not modified
        assert one.dtype == np.uint8 and one.shape == frame.rgb.shape
        assert np.abs(one.astype(int) - frame.rgb).mean() > 0.1


@pytest.mark.parametrize("shift", SHIFTS)
def test_rejects_bad_input(shift):
    frame = sample_frame("cartpole", size=(84, 84))
    with pytest.raises(ValueError):
        apply(shift, frame, 1.5)
    frame.rgb = frame.rgb.astype(np.float32)
    with pytest.raises(ValueError):
        apply(shift, frame, 0.5)


def test_frame_rotation_180_is_point_reflection(task):
    frame = sample_frame(task, size=(84, 84))
    out = apply("frame_rotation", frame, 1.0)
    assert np.abs(out.astype(int) - frame.rgb[::-1, ::-1]).max() <= 1


def test_frame_rotation_90_is_lossless_and_counterclockwise():
    frame = sample_frame("acrobot", size=(84, 84))
    out = apply("frame_rotation", frame, 0.5)
    assert np.abs(out.astype(int) - np.rot90(frame.rgb)).max() <= 1


@pytest.mark.parametrize("shift", ["frame_rotation", "camera"])
def test_geometry_commutes_with_resizing(task, shift):
    """Shifts act on the agent's square frame, so native-resolution output must agree with it."""
    native, small = sample_frame(task), sample_frame(task, size=(84, 84))
    a = cv2.resize(apply(shift, native, 0.6), (84, 84), interpolation=cv2.INTER_AREA)
    b = apply(shift, small, 0.6)
    assert np.abs(a.astype(int) - b).mean() < 2.0


@pytest.mark.parametrize("shift", ["frame_rotation", "camera"])
def test_no_black_corners(shift):
    frame = sample_frame("cartpole", size=(84, 84))
    for a in (0.2, 0.5, 0.8):
        assert apply(shift, frame, a).max(axis=2).min() > 40


def test_patch_permutation_moves_exact_nested_fraction():
    n, previous = 144, set()
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        perm = patch_permutation(12, a, 0)
        assert sorted(perm) == list(range(n))
        moved = set(np.flatnonzero(perm != np.arange(n)))
        assert len(moved) == round(a * n)
        assert previous <= moved
        previous = moved
    assert not np.array_equal(patch_permutation(12, 1.0, 0), patch_permutation(12, 1.0, 1))


def test_patch_shuffle_preserves_pixel_multiset():
    frame = sample_frame("acrobot", size=(84, 84))
    out = apply("patch_shuffle", frame, 1.0)
    np.testing.assert_array_equal(
        np.sort(out.reshape(-1, 3), axis=0), np.sort(frame.rgb.reshape(-1, 3), axis=0)
    )


def test_background_keeps_foreground_and_moves_over_time(task):
    frame = sample_frame(task, size=None)
    out = apply("background", frame, 1.0)
    fg, bg = frame.mask == 1.0, frame.mask == 0.0
    assert fg.sum() > 100
    np.testing.assert_array_equal(out[fg], frame.rgb[fg])
    assert np.abs(out[bg].astype(int) - frame.rgb[bg]).mean() > 20
    later, loop = apply("background", frame, 1.0, t=40), apply("background", frame, 1.0, t=3 + 128)
    assert np.abs(later[bg].astype(int) - out[bg]).mean() > 5
    np.testing.assert_array_equal(loop, out)
    nearby = apply("background", frame, 1.0, t=4)
    assert np.abs(nearby[bg].astype(int) - out[bg]).mean() < 10  # slow


def test_lighting_matches_formula_without_noise():
    frame = sample_frame("cartpole", size=(84, 84))
    params = {"contrast": 0.8, "brightness": 76.0, "noise_std": 0.0}
    out = PIXEL_SHIFTS["lighting"](frame.rgb, 0.5, 0, **params)
    expected = np.clip(np.rint(0.6 * (frame.rgb.astype(float) - 127.5) + 127.5 + 38.0), 0, 255)
    assert np.abs(out - expected).max() <= 1


@pytest.mark.parametrize("a", [0.25, 1.0])
def test_brightness_versions_mirror_each_other_and_keep_detail(task, a):
    frame = sample_frame(task, size=(84, 84))
    dark, light = apply("brightness_dark", frame, a), apply("brightness_light", frame, a)
    assert (dark <= frame.rgb).all() and (light >= frame.rgb).all()
    inverted = Frame(255 - frame.rgb, frame.background_rgb, frame.mask)
    mirrored = 255 - apply("brightness_dark", inverted, a).astype(int)
    assert np.abs(light - mirrored).max() <= 1
    # Full-scale contrast shrinks to 1 - 0.85 a, but nothing saturates at a single value.
    ramp = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    ramp = Frame(ramp, frame.background_rgb, None)
    for shift in ("brightness_dark", "brightness_light"):
        values = apply(shift, ramp, a)[..., 0].ravel().astype(int)
        assert values[-1] - values[0] == pytest.approx(255 * (1 - 0.85 * a), abs=1)
        assert np.diff(values).min() >= 0


def test_resolution_keeps_shape_and_mean_and_removes_detail(task):
    frame = sample_frame(task, size=(84, 84))
    n_rows = []
    for a in (0.25, 0.5, 0.75, 1.0):
        out = apply("resolution", frame, a)
        assert out.shape == frame.rgb.shape
        assert abs(out.mean() - frame.rgb.mean()) < 3
        n_rows.append(1 + np.any(out[1:] != out[:-1], axis=(1, 2)).sum())
        assert n_rows[-1] <= round(84 / 8**a)
    assert n_rows == sorted(n_rows, reverse=True)
