"""Observation shifts as pure functions on uint8 (H, W, 3) frames.

Every function takes ``(frame, a, rng_or_seed, **params)``, with effective strength ``a`` in
[0, 1], and returns a uint8 frame of the same shape. ``a = 0`` returns a bit-identical copy.
Ranges (``params``) come from ``configs/tasks.yaml``.

Geometry is defined on the *normalised unit square*, i.e. on the square frame the agent sees, not
on the native canvas. Applying a shift and then resizing therefore matches resizing and then
shifting, also for the non-square CartPole and LunarLander canvases.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

RngOrSeed = np.random.Generator | int | None

GRAY_AXIS = np.ones(3) / np.sqrt(3.0)


def _check(frame: np.ndarray, a: float) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected a uint8 (H, W, 3) frame, got {frame.dtype} {frame.shape}")
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"shift strength must be in [0, 1], got {a}")


# ------------------------------------------------------------------------------------------ hue
def rotation_matrix(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues rotation about the unit vector ``axis`` by ``theta`` radians, shape (3, 3)."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.cos(theta) * np.eye(3) + (1 - np.cos(theta)) * np.outer(axis, axis)) + np.sin(
        theta
    ) * cross


def hue_matrix(theta: float) -> np.ndarray:
    """Rotation about the gray axis (1, 1, 1) by ``theta`` radians: orthogonal, fixes grays."""
    return rotation_matrix(GRAY_AXIS, theta)


def random_rotation_geodesic(a: float, seed: int) -> np.ndarray:
    """Point ``a`` on the geodesic from I to a fixed random rotation Q(seed) in SO(3).

    Equals ``expm(a * logm(Q))``, computed in axis-angle form. Unlike the gray-axis rotation it
    does not fix grays and may clip colours.
    """
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(4)  # uniform random rotation as a unit quaternion
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    norm = np.linalg.norm(q[1:])
    return rotation_matrix(q[1:] / norm, a * 2 * np.arctan2(norm, q[0]))


def hue(
    frame: np.ndarray,
    a: float,
    rng: RngOrSeed = None,
    *,
    max_angle_deg: float,
    variant: str = "gray_axis",
) -> np.ndarray:
    """Rotate RGB space by ``a * max_angle_deg`` about the gray axis.

    ``variant='random_so3'`` instead follows the geodesic to a seeded random rotation; ``rng``
    must then be an integer seed, and ``max_angle_deg`` is ignored.
    """
    _check(frame, a)
    if a == 0:
        return frame.copy()
    if variant == "gray_axis":
        mat = hue_matrix(a * np.deg2rad(max_angle_deg))
    elif variant == "random_so3":
        if not isinstance(rng, (int, np.integer)):
            raise TypeError("variant='random_so3' needs an integer seed")
        mat = random_rotation_geodesic(a, int(rng))
    else:
        raise ValueError(f"unknown hue variant {variant!r}")
    return cv2.transform(frame, mat)  # rounds and saturates to uint8


# ------------------------------------------------------------------------------------- geometry
def _warp(
    frame: np.ndarray, angle_deg: float, scale: float = 1.0, shift_x: float = 0.0
) -> np.ndarray:
    """Similarity transform about the centre of the normalised square frame.

    Positive angles turn the picture counter-clockwise; ``shift_x`` is a fraction of the width.
    Out-of-frame pixels replicate the border: the track line, goal line, sky and terrain all meet
    the border, so replication extends the scene naturally and leaves no black corners.
    """
    h, w = frame.shape[:2]
    c, s = scale * np.cos(np.deg2rad(angle_deg)), scale * np.sin(np.deg2rad(angle_deg))
    linear = np.array([[c, s * w / h], [-s * h / w, c]])  # conjugated by diag(w, h)
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    offset = center + np.array([shift_x * w, 0.0]) - linear @ center
    mat = np.column_stack([linear, offset])
    return cv2.warpAffine(
        frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def frame_rotation(
    frame: np.ndarray, a: float, rng: RngOrSeed = None, *, max_angle_deg: float
) -> np.ndarray:
    """Rotate the whole frame about its centre by ``a * max_angle_deg`` (capped at 180) degrees.

    The Rotated-MNIST analogue. Corners of the original frame leave the view at angles that are
    not multiples of 90 degrees.
    """
    _check(frame, a)
    if a == 0:
        return frame.copy()
    return _warp(frame, min(a * max_angle_deg, 180.0))


def camera(
    frame: np.ndarray,
    a: float,
    rng: RngOrSeed = None,
    *,
    scale: float,
    rotation_deg: float,
    translation: float,
) -> np.ndarray:
    """Image-plane similarity: zoom ``1 + scale*a``, roll ``rotation_deg*a``, then pan right."""
    _check(frame, a)
    if a == 0:
        return frame.copy()
    return _warp(frame, rotation_deg * a, 1.0 + scale * a, translation * a)


# -------------------------------------------------------------------------------- patch shuffle
@lru_cache(maxsize=256)
def patch_permutation(grid: int, a: float, seed: int) -> np.ndarray:
    """Source patch index for every target patch, shape (grid**2,).

    A seeded random ordering of the patches is fixed once; the first ``k = round(a * grid**2)`` of
    them are permuted cyclically. Hence exactly k patches move (k = 1 is impossible and moves
    none), and the moved sets are nested as ``a`` grows.
    """
    n = grid * grid
    order = np.random.default_rng(seed).permutation(n)
    chosen = order[: int(round(a * n))]
    source = np.arange(n)
    source[chosen] = np.roll(chosen, 1)
    source.setflags(write=False)
    return source


def patch_shuffle(frame: np.ndarray, a: float, rng: RngOrSeed = 0, *, grid: int) -> np.ndarray:
    """Move a fraction ``a`` of the ``grid x grid`` patches with a fixed permutation.

    The Permuted-MNIST analogue. ``rng`` must be an integer seed, so that a task always has the
    same permutation. Frames not divisible by ``grid`` are resized up and back.
    """
    _check(frame, a)
    if not isinstance(rng, (int, np.integer)):
        raise TypeError("patch_shuffle needs an integer seed (the permutation must be fixed)")
    if a == 0:
        return frame.copy()
    h, w = frame.shape[:2]
    ph, pw = -(-h // grid), -(-w // grid)  # ceil
    work = frame
    if (ph * grid, pw * grid) != (h, w):
        work = cv2.resize(frame, (pw * grid, ph * grid), interpolation=cv2.INTER_LINEAR)
    patches = work.reshape(grid, ph, grid, pw, 3).swapaxes(1, 2).reshape(-1, ph, pw, 3)
    patches = patches[patch_permutation(grid, float(a), int(rng))]
    out = patches.reshape(grid, grid, ph, pw, 3).swapaxes(1, 2).reshape(ph * grid, pw * grid, 3)
    if out.shape != frame.shape:
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out)


# ----------------------------------------------------------------------------------- background
@lru_cache(maxsize=2048)
def background_texture(
    shape: tuple[int, int],
    t: int,
    seed: int,
    n_waves: int,
    period: int,
    low: float,
    high: float,
) -> np.ndarray:
    """Frame ``t`` of a seeded, slowly moving texture: float32 (H, W, 3) in ``[low, high]``.

    Each colour channel is a sum of ``n_waves`` plane waves (1-4 cycles per frame) whose phases
    advance by a whole number of turns per ``period`` steps, so the "video" loops seamlessly.
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    y = ((np.arange(h) + 0.5) / h)[:, None]
    x = ((np.arange(w) + 0.5) / w)[None, :]
    out = np.empty((h, w, 3), np.float32)
    for ch in range(3):
        cycles = rng.uniform(1.0, 4.0, n_waves)
        angle = rng.uniform(0.0, 2 * np.pi, n_waves)
        phase = rng.uniform(0.0, 2 * np.pi, n_waves)
        turns = rng.choice([-2, -1, 1, 2], n_waves)
        total = np.zeros((h, w))
        for c, d, p, k in zip(cycles, angle, phase, turns, strict=True):
            arg = c * (np.cos(d) * x + np.sin(d) * y) + k * (t % period) / period
            total += np.sin(2 * np.pi * arg + p)
        # A sum of n waves has std sqrt(n/2); tanh keeps it bounded with good contrast.
        out[..., ch] = low + (high - low) * (0.5 + 0.5 * np.tanh(total / np.sqrt(n_waves / 2)))
    out.setflags(write=False)
    return out


def background(
    frame: np.ndarray,
    a: float,
    rng: RngOrSeed = 0,
    *,
    mask: np.ndarray,
    background_rgb: tuple[int, int, int],
    t: int = 0,
    n_waves: int,
    period: int,
    low: float,
    high: float,
) -> np.ndarray:
    """Blend the plain background towards a moving texture, keeping the foreground.

    ``o = fg + (1 - mask) * ((1 - a) * b0 + a * b1(t))``, where ``b0`` is the original plain
    background colour (not a second texture), so that ``a = 0`` is exactly the identity.

    Args:
        mask: foreground coverage in [0, 1], shape (H, W), from ``render_frame(with_mask=True)``.
            Fractional values on anti-aliased edges composite without a colour halo.
        background_rgb: the known background colour ``b0``.
        t: step index of the background video.
        rng: integer seed of the texture.
    """
    _check(frame, a)
    if not isinstance(rng, (int, np.integer)):
        raise TypeError("background needs an integer seed (the texture must be fixed)")
    if a == 0:
        return frame.copy()
    tex = background_texture(
        frame.shape[:2], int(t) % period, int(rng), n_waves, period, float(low), float(high)
    )
    b0 = np.asarray(background_rgb, np.float32)
    # frame already contains (1 - mask) * b0, so only the difference has to be added.
    out = frame.astype(np.float32) + (1.0 - mask[..., None]) * np.float32(a) * (tex - b0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------- lighting
def lighting(
    frame: np.ndarray,
    a: float,
    rng: RngOrSeed = None,
    *,
    contrast: float,
    brightness: float,
    noise_std: float,
) -> np.ndarray:
    """Contrast loss, brightness offset and i.i.d. Gaussian pixel noise (0-255 units).

    ``clip(gamma * (o - 127.5) + 127.5 + beta + sigma * eps)`` with ``gamma = 1 - contrast * a``,
    ``beta = brightness * a`` and ``sigma = noise_std * a``.
    """
    _check(frame, a)
    if a == 0:
        return frame.copy()
    eps = np.random.default_rng(rng).standard_normal(frame.shape, dtype=np.float32)
    out = (1.0 - contrast * a) * (frame.astype(np.float32) - 127.5) + 127.5
    out = out + brightness * a + noise_std * a * eps
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------ brightness, resolution
def _fade(frame: np.ndarray, a: float, strength: float, target: float) -> np.ndarray:
    """Move every channel a fraction ``strength * a`` of the way to ``target`` (0 or 255)."""
    _check(frame, a)
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if a == 0:
        return frame.copy()
    k = strength * a
    return np.rint((1.0 - k) * frame.astype(np.float32) + k * target).astype(np.uint8)


def brightness_dark(
    frame: np.ndarray, a: float, rng: RngOrSeed = None, *, strength: float
) -> np.ndarray:
    """Fade towards black: ``o * (1 - strength * a)``. Nothing clips, so no detail is cut off."""
    return _fade(frame, a, strength, 0.0)


def brightness_light(
    frame: np.ndarray, a: float, rng: RngOrSeed = None, *, strength: float
) -> np.ndarray:
    """Fade towards white by the same fraction: the mirror image of ``brightness_dark``."""
    return _fade(frame, a, strength, 255.0)


def resolution(
    frame: np.ndarray, a: float, rng: RngOrSeed = None, *, max_factor: float
) -> np.ndarray:
    """Average the frame down by ``max_factor ** a`` per side, then enlarge it back as blocks.

    The output keeps the input size, so the agent's network needs no change. The exponent makes
    equal steps in ``a`` remove equal proportions of the remaining detail. Grid sizes are rounded
    to whole pixels.
    """
    _check(frame, a)
    if max_factor < 1:
        raise ValueError(f"max_factor must be at least 1, got {max_factor}")
    if a == 0:
        return frame.copy()
    h, w = frame.shape[:2]
    factor = max_factor**a
    small = (max(1, round(w / factor)), max(1, round(h / factor)))
    coarse = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)


PIXEL_SHIFTS = {
    "observation_hue": hue,
    "frame_rotation": frame_rotation,
    "patch_shuffle": patch_shuffle,
    "background": background,
    "camera": camera,
    "lighting": lighting,
    "brightness_dark": brightness_dark,
    "brightness_light": brightness_light,
    "resolution": resolution,
}

# The shifts of the original protocol: the zero-shot calibration and the main gallery grid use
# these. The others work in ``ShiftWrapper`` but have no calibrated magnitudes yet.
CALIBRATED_SHIFTS = (
    "observation_hue",
    "frame_rotation",
    "patch_shuffle",
    "background",
    "camera",
    "lighting",
)


def apply_pixel_shift(
    shift_type: str,
    frame: np.ndarray,
    a: float,
    *,
    params: dict,
    seed: int,
    noise_rng: np.random.Generator | None = None,
    mask: np.ndarray | None = None,
    background_rgb: tuple[int, int, int] | None = None,
    t: int = 0,
) -> np.ndarray:
    """Dispatch to a pixel shift by name with its config ``params``.

    ``seed`` fixes per-task randomness (texture, permutation); ``noise_rng`` drives per-step
    noise and is used by ``lighting`` only.
    """
    fn = PIXEL_SHIFTS[shift_type]
    if shift_type == "background":
        if mask is None or background_rgb is None:
            raise ValueError("the background shift needs a foreground mask and background colour")
        return fn(frame, a, seed, mask=mask, background_rgb=background_rgb, t=t, **params)
    rng = noise_rng if shift_type == "lighting" and noise_rng is not None else seed
    return fn(frame, a, rng, **params)
