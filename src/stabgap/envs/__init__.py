"""Environments with configurable colours and physics."""

from stabgap.envs.registry import available_tasks, has_box2d, make_base_env, max_episode_steps

__all__ = ["available_tasks", "has_box2d", "make_base_env", "max_episode_steps"]
