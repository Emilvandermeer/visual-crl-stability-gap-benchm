"""LunarLander with a configurable palette and per-instance engine powers.

Importing this module requires Box2D.
"""

from __future__ import annotations

from gymnasium.envs.box2d import lunar_lander as ll

from stabgap.envs.palettes import Palette
from stabgap.envs.rendering import PaletteRenderMixin


class ColorLunarLanderEnv(PaletteRenderMixin, ll.LunarLander):
    """LunarLander (discrete actions) with a palette and instance-level physics knobs.

    * ``gravity`` [negative, Box2D units]: read by ``reset()`` when the world is rebuilt.
      Gymnasium checks its (-12, 0) range only in the constructor, so shifts may leave it.
    * ``enable_wind``, ``wind_power``, ``turbulence_power``: ordinary instance attributes.
    * ``main_engine_power``, ``side_engine_power``: module-level constants in Gymnasium. They are
      swapped in for the duration of each ``step`` and always restored, so other instances in the
      same process are unaffected. Not safe across threads; use processes instead.

    Render at most once per step: drawing a frame ages the (purely decorative) flame particles.
    """

    task_name = "lunarlander"
    native_size = (ll.VIEWPORT_W, ll.VIEWPORT_H)

    def __init__(self, render_mode: str | None = None, palette: str = "saturated"):
        super().__init__(render_mode=render_mode)
        self._init_palette(palette)
        self.main_engine_power = ll.MAIN_ENGINE_POWER
        self.side_engine_power = ll.SIDE_ENGINE_POWER

    def step(self, action):
        stock = ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER
        ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER = self.main_engine_power, self.side_engine_power
        try:
            return super().step(action)
        finally:
            ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER = stock

    def _before_frame(self) -> None:
        for p in self.particles:  # same ageing rule as the stock render
            p.ttl -= 0.15
        self._clean_particles(False)

    def _draw(self, surf, palette: Palette) -> None:
        # Geometry follows gymnasium 1.4 LunarLander.render. Differences: terrain is filled
        # explicitly (stock paints the sky over a white surface), flags are drawn once per frame
        # instead of once per body, and flame particles have one colour.
        import pygame
        from pygame import gfxdraw

        sc = ll.SCALE
        for p1, p2, *_ in self.sky_polys:
            ground = [(p1[0] * sc, p1[1] * sc), (p2[0] * sc, p2[1] * sc)]
            ground += [(p2[0] * sc, 0), (p1[0] * sc, 0)]
            pygame.draw.polygon(surf, palette["terrain"], ground)
            pygame.draw.aaline(surf, palette["terrain"], ground[0], ground[1])

        for p in self.particles:
            for f in p.fixtures:
                center = f.body.transform * f.shape.pos * sc
                pygame.draw.circle(surf, palette["flame"], center, f.shape.radius * sc)

        for body in self.drawlist:
            role = "lander" if body is self.lander else "leg"
            edge = "lander_edge" if body is self.lander else "leg"
            for f in body.fixtures:
                path = [f.body.transform * v * sc for v in f.shape.vertices]
                pygame.draw.polygon(surf, palette[role], path)
                gfxdraw.aapolygon(surf, path, palette[role])
                pygame.draw.aalines(surf, palette[edge], True, path)

        for x in (self.helipad_x1 * sc, self.helipad_x2 * sc):
            y1 = self.helipad_y * sc
            y2 = y1 + 50
            flag = [(x, y2), (x, y2 - 10), (x + 25, y2 - 5)]
            pygame.draw.line(surf, palette["pole"], (x, y1), (x, y2))
            pygame.draw.polygon(surf, palette["flag"], flag)
            gfxdraw.aapolygon(surf, flag, palette["flag"])
