"""Physics (dynamics) shifts: per-task parameter adapters and the relative scaling rule."""

from __future__ import annotations

from collections.abc import Mapping

import gymnasium as gym


def scale_params(
    reference: Mapping[str, float], signs: Mapping[str, int], delta: float
) -> dict[str, float]:
    """Signed relative scaling: ``p_new = p_old * (1 + delta * sign)`` for each key of ``signs``.

    Over the scaled parameters, ``||p_new - p_old||_2 / ||p_old||_2 == delta`` exactly, whatever
    the signs. ``delta`` must lie in [0, 1).
    """
    if not 0.0 <= delta < 1.0:
        raise ValueError(f"delta must be in [0, 1), got {delta}")
    bad = {k: s for k, s in signs.items() if s not in (-1, 1)}
    if bad:
        raise ValueError(f"signs must be -1 or +1, got {bad}")
    return {k: reference[k] * (1.0 + delta * s) for k, s in signs.items()}


class PhysicsAdapter:
    """Reads and writes the physics parameters of one env instance.

    The values present at construction are the reference ("default") physics. Construction fails
    if any expected attribute is missing in the installed Gymnasium version.
    """

    params: tuple[str, ...] = ()
    additive: tuple[str, ...] = ()  # reference value is effectively zero (wind)

    def __init__(self, env: gym.Env):
        self.env = env.unwrapped
        missing = [p for p in (*self.params, *self.additive) if not hasattr(self.env, p)]
        if missing:
            raise AttributeError(
                f"{type(self.env).__name__} has no physics parameter(s) {missing}; "
                f"gymnasium {gym.__version__} may have renamed them"
            )
        self.defaults = self.get_params()

    def get_params(self) -> dict[str, float]:
        """Current values of all multiplicative parameters (SI or Box2D units)."""
        return {p: float(getattr(self.env, p)) for p in self.params}

    def set_params(self, values: Mapping[str, float]) -> None:
        """Set parameters by name, then recompute derived constants."""
        unknown = set(values) - set(self.params) - set(self.additive)
        if unknown:
            raise KeyError(f"unknown physics parameter(s) {sorted(unknown)}; have {self.params}")
        for k, v in values.items():
            setattr(self.env, k, float(v))
        self.post_set()

    def reset_to_defaults(self) -> None:
        """Restore the reference physics."""
        self.set_params(self.defaults)

    def post_set(self) -> None:
        """Hook: recompute constants derived from the parameters."""

    def apply(
        self,
        m: float,
        delta_max: float,
        signs: Mapping[str, int],
        additive_max: Mapping[str, float] | None = None,
    ) -> None:
        """Set the physics for effective strength ``m`` in [0, 1]; ``m = 0`` is the reference."""
        unknown = set(signs) - set(self.params) - set(self.additive)
        if unknown:
            raise KeyError(f"unknown physics parameter(s) {sorted(unknown)}; have {self.params}")
        self.reset_to_defaults()
        if m == 0:
            return
        relative = {k: s for k, s in signs.items() if k in self.params}
        values = scale_params(self.defaults, relative, m * delta_max)
        values |= {k: m * (additive_max or {})[k] for k in signs if k in self.additive}
        self.set_params(values)


class CartPolePhysics(PhysicsAdapter):
    """CartPole. ``length`` is half the pole length [m]; the drawn pole keeps its reference size."""

    params = ("masscart", "masspole", "length", "force_mag", "gravity")

    def post_set(self) -> None:
        self.env.total_mass = self.env.masspole + self.env.masscart
        self.env.polemass_length = self.env.masspole * self.env.length


class AcrobotPhysics(PhysicsAdapter):
    """Acrobot. Centres of mass stay at mid-link; the drawn links keep their reference size.

    The moment of inertia stays at 1: in Gymnasium it is an independent constant that does not
    follow from mass and length (a uniform unit rod would have 1/12).
    """

    params = ("LINK_MASS_1", "LINK_MASS_2", "LINK_LENGTH_1", "LINK_LENGTH_2", "gravity")

    def __init__(self, env: gym.Env):
        e = env.unwrapped
        self._com_fraction = (
            e.LINK_COM_POS_1 / e.LINK_LENGTH_1,
            e.LINK_COM_POS_2 / e.LINK_LENGTH_2,
        )
        super().__init__(env)

    def post_set(self) -> None:
        self.env.LINK_COM_POS_1 = self._com_fraction[0] * self.env.LINK_LENGTH_1
        self.env.LINK_COM_POS_2 = self._com_fraction[1] * self.env.LINK_LENGTH_2


class LunarLanderPhysics(PhysicsAdapter):
    """LunarLander gravity and engine powers (relative), wind and turbulence (additive).

    Wind is disabled in the stock env, so its effective reference value is zero; enabling it also
    consumes two extra random draws at reset. Changes take effect at the next ``reset()``.
    """

    params = ("gravity", "main_engine_power", "side_engine_power")
    additive = ("wind_power", "turbulence_power")

    def reset_to_defaults(self) -> None:
        self.env.enable_wind = False
        super().reset_to_defaults()

    def set_params(self, values: Mapping[str, float]) -> None:
        super().set_params(values)
        wind = {"wind_power": 0.0, "turbulence_power": 0.0}
        wind |= {k: float(values[k]) for k in self.additive if k in values}
        if any(k in values for k in self.additive):
            for k, v in wind.items():
                setattr(self.env, k, v)
            self.env.enable_wind = any(v > 0 for v in wind.values())


ADAPTERS: dict[str, type[PhysicsAdapter]] = {
    "cartpole": CartPolePhysics,
    "acrobot": AcrobotPhysics,
    "lunarlander": LunarLanderPhysics,
}


def make_adapter(env: gym.Env) -> PhysicsAdapter:
    """Adapter for a base env made by :func:`stabgap.envs.make_base_env`."""
    return ADAPTERS[env.unwrapped.task_name](env)
