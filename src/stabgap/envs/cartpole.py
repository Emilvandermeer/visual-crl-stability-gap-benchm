"""CartPole with a configurable palette; physics are inherited unchanged."""

from __future__ import annotations

from gymnasium.envs.classic_control.cartpole import CartPoleEnv

from stabgap.envs.palettes import Palette
from stabgap.envs.rendering import PaletteRenderMixin


class ColorCartPoleEnv(PaletteRenderMixin, CartPoleEnv):
    """CartPole whose colours come from a palette.

    The pole is always drawn at the *reference* length, even when a physics shift changes
    ``self.length``: physics shifts must leave the picture invariant.
    """

    task_name = "cartpole"
    native_size = (600, 400)

    def __init__(self, render_mode: str | None = None, palette: str = "saturated"):
        super().__init__(render_mode=render_mode)
        self._init_palette(palette)
        self.reference_length = self.length  # half pole length [m]

    def render(self):
        physical, self.length = self.length, self.reference_length
        try:
            return super().render()
        finally:
            self.length = physical

    def render_frame(self, size=None, with_mask=False):
        # The stock code path reads self.length, so pin it here as well.
        physical, self.length = self.length, self.reference_length
        try:
            return super().render_frame(size, with_mask)
        finally:
            self.length = physical

    def _draw(self, surf, palette: Palette) -> None:
        # Geometry copied from gymnasium 1.4 CartPoleEnv.render; only the colours differ.
        import pygame
        from pygame import gfxdraw

        x = self.state
        scale = self.screen_width / (self.x_threshold * 2)
        polewidth, polelen = 10.0, scale * (2 * self.reference_length)
        cartwidth, cartheight = 50.0, 30.0

        le, r, t, b = -cartwidth / 2, cartwidth / 2, cartheight / 2, -cartheight / 2
        axleoffset = cartheight / 4.0
        cartx = x[0] * scale + self.screen_width / 2.0
        carty = 100
        cart = [(cx + cartx, cy + carty) for cx, cy in [(le, b), (le, t), (r, t), (r, b)]]
        gfxdraw.aapolygon(surf, cart, palette["cart"])
        gfxdraw.filled_polygon(surf, cart, palette["cart"])

        le, r, t, b = -polewidth / 2, polewidth / 2, polelen - polewidth / 2, -polewidth / 2
        pole = []
        for coord in [(le, b), (le, t), (r, t), (r, b)]:
            v = pygame.math.Vector2(coord).rotate_rad(-x[2])
            pole.append((v[0] + cartx, v[1] + carty + axleoffset))
        gfxdraw.aapolygon(surf, pole, palette["pole"])
        gfxdraw.filled_polygon(surf, pole, palette["pole"])

        axle = (int(cartx), int(carty + axleoffset), int(polewidth / 2), palette["axle"])
        gfxdraw.aacircle(surf, *axle)
        gfxdraw.filled_circle(surf, *axle)
        gfxdraw.hline(surf, 0, self.screen_width, carty, palette["track"])
