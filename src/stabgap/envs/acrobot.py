"""Acrobot with a configurable palette and configurable gravity."""

from __future__ import annotations

from gymnasium.envs.classic_control.acrobot import AcrobotEnv
from numpy import cos, pi, sin

from stabgap.envs.palettes import Palette
from stabgap.envs.rendering import PaletteRenderMixin


class ColorAcrobotEnv(PaletteRenderMixin, AcrobotEnv):
    """Acrobot whose colours come from a palette, with ``gravity`` [m/s^2] as an attribute.

    Gymnasium hard-codes ``g = 9.8`` inside ``_dsdt``, hence the override. The links are always
    drawn at their *reference* lengths, so physics shifts leave the picture invariant. The goal
    test ``-cos(t1) - cos(t1 + t2) > 1`` depends on the angles only, so link-length shifts change
    neither the reward nor the termination rule.
    """

    task_name = "acrobot"
    native_size = (AcrobotEnv.SCREEN_DIM, AcrobotEnv.SCREEN_DIM)

    def __init__(self, render_mode: str | None = None, palette: str = "saturated"):
        super().__init__(render_mode=render_mode)
        self._init_palette(palette)
        self.gravity = 9.8
        self.reference_lengths = (self.LINK_LENGTH_1, self.LINK_LENGTH_2)  # [m]

    def _dsdt(self, s_augmented):
        # Copied from gymnasium 1.4 AcrobotEnv._dsdt; only `g` is now an attribute.
        m1, m2 = self.LINK_MASS_1, self.LINK_MASS_2
        l1 = self.LINK_LENGTH_1
        lc1, lc2 = self.LINK_COM_POS_1, self.LINK_COM_POS_2
        i1 = i2 = self.LINK_MOI
        g = self.gravity
        a = s_augmented[-1]
        theta1, theta2, dtheta1, dtheta2 = s_augmented[:-1]
        d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * cos(theta2)) + i1 + i2
        d2 = m2 * (lc2**2 + l1 * lc2 * cos(theta2)) + i2
        phi2 = m2 * lc2 * g * cos(theta1 + theta2 - pi / 2.0)
        phi1 = (
            -m2 * l1 * lc2 * dtheta2**2 * sin(theta2)
            - 2 * m2 * l1 * lc2 * dtheta2 * dtheta1 * sin(theta2)
            + (m1 * lc1 + m2 * l1) * g * cos(theta1 - pi / 2)
            + phi2
        )
        if self.book_or_nips == "nips":
            ddtheta2 = (a + d2 / d1 * phi1 - phi2) / (m2 * lc2**2 + i2 - d2**2 / d1)
        else:
            ddtheta2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dtheta1**2 * sin(theta2) - phi2) / (
                m2 * lc2**2 + i2 - d2**2 / d1
            )
        ddtheta1 = -(d2 * ddtheta2 + phi1) / d1
        return dtheta1, dtheta2, ddtheta1, ddtheta2, 0.0

    def _pinned(self, fn, *args):
        """Call ``fn`` with the link lengths pinned to their reference values."""
        physical = self.LINK_LENGTH_1, self.LINK_LENGTH_2
        self.LINK_LENGTH_1, self.LINK_LENGTH_2 = self.reference_lengths
        try:
            return fn(*args)
        finally:
            self.LINK_LENGTH_1, self.LINK_LENGTH_2 = physical

    def render(self):
        return self._pinned(super().render)

    def render_frame(self, size=None, with_mask=False):
        return self._pinned(super().render_frame, size, with_mask)

    def _draw(self, surf, palette: Palette) -> None:
        # Geometry copied from gymnasium 1.4 AcrobotEnv.render; only the colours differ.
        import pygame
        from pygame import gfxdraw

        s = self.state
        l1, l2 = self.reference_lengths
        scale = self.SCREEN_DIM / ((l1 + l2 + 0.2) * 2)
        offset = self.SCREEN_DIM / 2

        pygame.draw.line(
            surf,
            palette["line"],
            (-2.2 * scale + offset, scale + offset),
            (2.2 * scale + offset, scale + offset),
        )
        elbow = (l1 * sin(s[0]) * scale, -l1 * cos(s[0]) * scale)
        links = [
            ((0.0, 0.0), s[0] - pi / 2, l1 * scale, palette["link1"]),
            (elbow, s[0] + s[1] - pi / 2, l2 * scale, palette["link2"]),
        ]
        half = 0.1 * scale
        for (x, y), th, length, color in links:
            x, y = x + offset, y + offset
            corners = []
            for coord in [(0, -half), (0, half), (length, half), (length, -half)]:
                v = pygame.math.Vector2(coord).rotate_rad(th)
                corners.append((v[0] + x, v[1] + y))
            gfxdraw.aapolygon(surf, corners, color)
            gfxdraw.filled_polygon(surf, corners, color)
            gfxdraw.aacircle(surf, int(x), int(y), int(half), palette["joint"])
            gfxdraw.filled_circle(surf, int(x), int(y), int(half), palette["joint"])
