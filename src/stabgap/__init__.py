"""stabgap: pixel-based continual RL "stability gap" benchmark.

Importing the package selects SDL's dummy video driver (unless the user already set one), so
every environment renders off-screen. This must happen before pygame is first imported.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

__version__ = "0.1.0"
