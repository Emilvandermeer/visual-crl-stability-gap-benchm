"""Colour palettes for the render subclasses.

The stock renders are (nearly) gray, and a hue rotation about the gray axis fixes grays, so it is
almost a no-op on them. The ``saturated`` palettes give every element a distinct strong hue.

Colours are generated as ``mean + A * cos(phi - {0, 120, 240} deg)`` with
``A <= min(mean, 1 - mean)``. Such a colour stays inside the RGB cube under *every* rotation about
the gray axis, so the hue shift never clips and is lossless up to uint8 rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RGB = tuple[int, int, int]


def gamut_safe(hue_deg: float, mean: float, saturation: float = 0.95) -> RGB:
    """RGB colour (0-255) with the given hue (degrees), channel mean and saturation in [0, 1]."""
    amp = saturation * min(mean, 1.0 - mean)
    phase = np.deg2rad(hue_deg - np.array([0.0, 120.0, 240.0]))
    r, g, b = np.rint(255.0 * (mean + amp * np.cos(phase))).astype(int)
    return int(r), int(g), int(b)


@dataclass(frozen=True)
class Palette:
    """Mapping from drawing roles to RGB colours; ``background`` is a single known colour."""

    name: str
    background: RGB
    roles: dict[str, RGB]

    def __getitem__(self, role: str) -> RGB:
        return self.roles[role]

    def as_mask(self) -> Palette:
        """White-on-black version: rendering with it yields the anti-aliased foreground mask."""
        return Palette("mask", (0, 0, 0), {k: (255, 255, 255) for k in self.roles})


PALETTES: dict[str, dict[str, Palette]] = {
    "cartpole": {
        "stock": Palette(
            "stock",
            (255, 255, 255),
            {
                "track": (0, 0, 0),
                "cart": (0, 0, 0),
                "pole": (202, 152, 101),
                "axle": (129, 132, 203),
            },
        ),
        "saturated": Palette(
            "saturated",
            gamut_safe(225, 0.30),
            {
                "track": gamut_safe(120, 0.45),
                "cart": gamut_safe(0, 0.50),
                "pole": gamut_safe(55, 0.60),
                "axle": gamut_safe(300, 0.55),
            },
        ),
    },
    "acrobot": {
        "stock": Palette(
            "stock",
            (255, 255, 255),
            {
                "line": (0, 0, 0),
                "link1": (0, 204, 204),
                "link2": (0, 204, 204),
                "joint": (204, 204, 0),
            },
        ),
        "saturated": Palette(
            "saturated",
            gamut_safe(225, 0.30),
            {
                "line": gamut_safe(120, 0.50),
                "link1": gamut_safe(0, 0.50),
                "link2": gamut_safe(55, 0.60),
                "joint": gamut_safe(300, 0.55),
            },
        ),
    },
    "lunarlander": {
        # Stock colours: the sky polygons are black and the terrain is the white surface.
        "stock": Palette(
            "stock",
            (0, 0, 0),
            {
                "terrain": (255, 255, 255),
                "lander": (128, 102, 230),
                "lander_edge": (77, 77, 128),
                "leg": (128, 102, 230),
                "pole": (255, 255, 255),
                "flag": (204, 204, 0),
                "flame": (255, 127, 127),
            },
        ),
        "saturated": Palette(
            "saturated",
            gamut_safe(225, 0.25),
            {
                "terrain": gamut_safe(120, 0.40),
                "lander": gamut_safe(0, 0.50),
                "lander_edge": gamut_safe(330, 0.60),
                "leg": gamut_safe(300, 0.55),
                "pole": gamut_safe(180, 0.65),
                "flag": gamut_safe(55, 0.60),
                "flame": gamut_safe(30, 0.60),
            },
        ),
    },
}


def get_palette(task: str, name: str) -> Palette:
    """Look up a palette by task and name (``'stock'`` or ``'saturated'``)."""
    try:
        return PALETTES[task][name]
    except KeyError as e:
        raise KeyError(
            f"no palette {name!r} for task {task!r}; have {list(PALETTES.get(task, {}))}"
        ) from e
