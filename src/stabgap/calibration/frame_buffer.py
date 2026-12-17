"""Memory-efficient replay buffer for frame-stacked images."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples


class FrameStackReplayBuffer(ReplayBuffer):
    """Stores every 84x84x3 frame once and rebuilds the stacks when sampling.

    SB3's buffer keeps full ``obs`` and ``next_obs`` stacks: 127 kB per transition for a stack of
    three RGB frames, or 12.7 GB for 1e5 transitions. This one needs 21 kB (2.1 GB) and returns
    identical samples, including time-limit handling. Frames live on the training device, so
    batches need no host-to-device copy. Single env, channel-first uint8 images.

    With ``n_steps > 1`` samples carry n-step returns discounted by ``gamma``, computed as in SB3's
    ``NStepReplayBuffer``.
    """

    def __init__(
        self,
        buffer_size,
        observation_space,
        action_space,
        device="auto",
        n_envs=1,
        optimize_memory_usage=False,
        handle_timeout_termination=True,
        n_stack=3,
        n_steps=1,
        gamma=0.99,
    ):
        if n_envs != 1 or optimize_memory_usage:
            raise ValueError("FrameStackReplayBuffer needs n_envs=1 without optimize_memory_usage")
        # The parent allocates full observation stacks, so give it a dummy one-pixel space.
        tiny = gym.spaces.Box(0, 255, (1, 1, 1), np.uint8)
        super().__init__(buffer_size, tiny, action_space, device, 1, False, True)
        self.observation_space, self.obs_shape = observation_space, observation_space.shape
        self.handle_timeout_termination = handle_timeout_termination
        del self.next_observations
        channels, h, w = observation_space.shape
        if channels % n_stack:
            raise ValueError(f"{channels} channels do not divide into {n_stack} frames")
        self.n_stack, self.c = n_stack, channels // n_stack
        self.n_steps, self.gamma = n_steps, gamma
        self.observations = th.zeros(
            (self.buffer_size, self.c, h, w), dtype=th.uint8, device=self.device
        )
        self.age = np.zeros(self.buffer_size, np.int64)  # steps since episode start
        self._terminal: dict[int, th.Tensor] = {}  # slot -> final frame of its episode
        self._next_age = 0

    def _newest_frame(self, obs: np.ndarray) -> th.Tensor:
        return th.from_numpy(np.ascontiguousarray(obs[0, -self.c :])).to(self.device)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        i = self.pos
        self._terminal.pop(i, None)
        if self._next_age == 0:  # later frames were already written as a "next" frame
            self.observations[i] = self._newest_frame(obs)
        self.actions[i] = np.asarray(action).reshape(1, self.action_dim)
        self.rewards[i], self.dones[i] = reward, done
        self.timeouts[i] = [info.get("TimeLimit.truncated", False) for info in infos]
        self.age[i] = self._next_age
        self._next_age = 0 if done[0] else self._next_age + 1
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full, self.pos = True, 0
        if done[0]:
            self._terminal[i] = self._newest_frame(next_obs).clone()
        else:
            self.observations[self.pos] = self._newest_frame(next_obs)

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        if self.full:
            # Slot `pos` may already hold the pending next frame, and the following n_stack - 1
            # slots would need history that has been overwritten.
            offset = np.random.randint(self.n_stack, self.buffer_size, batch_size)  # noqa: NPY002
            idx = (self.pos + offset) % self.buffer_size
        else:
            idx = np.random.randint(0, self.pos, batch_size)  # noqa: NPY002
        return self._get_samples(idx, env)

    def _stacks(self, slots: np.ndarray, following: bool) -> th.Tensor:
        """Observation stacks at ``slots``, or the stacks that follow them if ``following``."""
        lags = np.arange(self.n_stack - 1, -1, -1) - int(following)  # oldest to newest frame
        frames = self.observations[self._to_device((slots[:, None] - lags) % self.buffer_size)]
        padding = self.age[slots][:, None] < lags
        frames[self._to_device(padding)] = 0  # zero padding before the episode start
        if following:
            for j in np.flatnonzero(self.dones[slots, 0]):
                frames[int(j), -1] = self._terminal[int(slots[j])]
        return frames.reshape(len(slots), *self.obs_shape)

    def _get_samples(self, batch_inds: np.ndarray, env=None) -> ReplayBufferSamples:
        steps = np.arange(self.n_steps)
        seq = (batch_inds[:, None] + steps) % self.buffer_size
        # A return stops at the end of its episode or at the newest stored transition.
        newest = (self.pos - 1) % self.buffer_size
        stop = (self.dones[seq, 0] > 0) | (seq == newest)
        length = np.where(stop.any(axis=1), stop.argmax(axis=1), self.n_steps - 1)
        rewards = self._normalize_reward(self.rewards[seq, 0], env)
        rewards = (rewards * self.gamma**steps * (steps <= length[:, None])).sum(1, keepdims=True)
        last = seq[np.arange(len(seq)), length]
        dones = self.dones[last, 0]
        if self.handle_timeout_termination:
            dones = dones * (1 - self.timeouts[last, 0])
        discounts = self.gamma ** (length + 1.0).reshape(-1, 1)
        return ReplayBufferSamples(
            observations=self._stacks(batch_inds, following=False),
            actions=self._to_device(self.actions[batch_inds, 0]),
            next_observations=self._stacks(last, following=True),
            dones=self._to_device(dones.reshape(-1, 1).astype(np.float32)),
            rewards=self._to_device(rewards.astype(np.float32)),
            discounts=self._to_device(discounts.astype(np.float32)) if self.n_steps > 1 else None,
        )

    def _to_device(self, x: np.ndarray) -> th.Tensor:
        return th.as_tensor(x, device=self.device)
