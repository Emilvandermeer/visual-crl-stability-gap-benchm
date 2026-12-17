"""Shared off-screen rendering for the recoloured environments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from stabgap.envs.palettes import Palette, get_palette


@dataclass
class Frame:
    """A rendered frame. ``mask`` is foreground coverage in [0, 1], or None if not requested."""

    rgb: np.ndarray  # uint8, (H, W, 3)
    background_rgb: tuple[int, int, int]
    mask: np.ndarray | None = None  # float32, (H, W)


def resize(img: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    """Area-resize to ``size = (height, width)`` pixels; None keeps the native size."""
    if size is None or img.shape[:2] == tuple(size):
        return img
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def resize_on_plain_background(
    img: np.ndarray, size: tuple[int, int] | None, background: tuple[int, ...]
) -> np.ndarray:
    """Same result as :func:`resize` for a (H, W, 4) image that is mostly one colour, but faster.

    The area weights repeat every ``H / gcd(H, h)`` source rows (columns likewise), so blocks of
    that size can be resized independently; blocks of pure ``background`` are filled directly.
    """
    if size is None or img.shape[:2] == tuple(size):
        return img
    (src_h, src_w), (dst_h, dst_w) = img.shape[:2], size
    blocks_y, blocks_x = math.gcd(src_h, dst_h), math.gcd(src_w, dst_w)
    sy, sx = src_h // blocks_y, src_w // blocks_x
    dy, dx = dst_h // blocks_y, dst_w // blocks_x
    out = np.empty((dst_h, dst_w, 4), np.uint8)
    out[:] = background
    code = np.array(background, np.uint8).view(np.uint32)[0]
    foreground = img.view(np.uint32)[..., 0] != code
    for b in range(blocks_y):
        cols = np.flatnonzero(foreground[b * sy : (b + 1) * sy].any(axis=0))
        if len(cols) == 0:
            continue
        x0, x1 = cols[0] // sx, cols[-1] // sx + 1
        out[b * dy : (b + 1) * dy, x0 * dx : x1 * dx] = cv2.resize(
            img[b * sy : (b + 1) * sy, x0 * sx : x1 * sx],
            ((x1 - x0) * dx, dy),
            interpolation=cv2.INTER_AREA,
        )
    return out


class PaletteRenderMixin:
    """Adds a colour-parameterised render to a Gymnasium env without touching its physics.

    Subclasses set ``task_name`` and ``native_size`` (width, height) and implement
    ``_draw(surface, palette)`` in the env's y-up screen coordinates.
    """

    task_name: str
    native_size: tuple[int, int]
    palette: Palette

    def _init_palette(self, palette: str) -> None:
        self.palette = get_palette(self.task_name, palette)
        self._mask_palette = self.palette.as_mask()
        self._surface = None
        self._flipped: np.ndarray | None = None

    def _draw(self, surf, palette: Palette) -> None:
        raise NotImplementedError

    def _before_frame(self) -> None:
        """Hook run once per recoloured frame (not for the mask pass)."""

    def _raster(self, palette: Palette) -> np.ndarray:
        """Draw with ``palette`` and return a native-size (H, W, 4) uint8 BGRX image."""
        import pygame

        w, h = self.native_size
        if self._surface is None:
            self._surface = pygame.Surface((w, h), depth=32)
        self._surface.fill(palette.background)
        self._draw(self._surface, palette)
        raw = np.frombuffer(self._surface.get_buffer(), np.uint8).reshape(h, w, 4)
        # The envs draw y-up. Flipping into a reused buffer avoids a 1 MB allocation per frame;
        # callers must not keep a reference to the result.
        if self._flipped is None:
            self._flipped = np.empty((h, w, 4), np.uint8)
        return cv2.flip(raw, 0, dst=self._flipped)

    def _raster_resized(self, palette: Palette, size: tuple[int, int] | None) -> np.ndarray:
        r, g, b = palette.background
        return resize_on_plain_background(self._raster(palette), size, (b, g, r, 0))

    def render_frame(self, size: tuple[int, int] | None = None, with_mask: bool = False) -> Frame:
        """Render once, resized to ``size = (height, width)``; optionally with a foreground mask.

        The mask comes from a second drawing pass in white on black, so its values are the exact
        anti-aliased coverage rather than a colour threshold.
        """
        if self.palette.name == "stock":
            rgb = resize(super().render(), size)
        else:
            self._before_frame()
            rgb = cv2.cvtColor(self._raster_resized(self.palette, size), cv2.COLOR_BGRA2RGB)
        mask = None
        if with_mask:
            coverage = self._raster_resized(self._mask_palette, size)[..., 0]
            mask = coverage.astype(np.float32) / 255.0
        return Frame(rgb, self.palette.background, mask)

    def render(self):
        """Native-resolution RGB frame (stock code path when ``palette='stock'``)."""
        if self.render_mode != "rgb_array" or self.palette.name == "stock":
            return super().render()
        return self.render_frame().rgb
