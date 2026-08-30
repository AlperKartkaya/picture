"""A tiny partially observed cooperative tracking environment.

This environment is deliberately small. It exists to make the simulator
interface and data contract concrete before adding a learned model.
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
from pettingzoo.utils.env import ParallelEnv


class CooperativeTrackingEnv(ParallelEnv):
    """Two point agents track a moving target with local observations.

    The target follows deterministic constant-velocity dynamics. Each agent
    controls a 2-D velocity command and observes its own position/velocity plus
    a target-relative vector only when the target is in its local sensor range.
    The hidden state is exposed in ``info[agent]["ground_truth_state"]`` for
    trajectory collection and evaluation; it is not part of the observation.

    Observation (shape ``(7,)``, ``float32``):

    ``[agent_x, agent_y, velocity_x, velocity_y,
    relative_target_x, relative_target_y, target_visible]``.

    Action (shape ``(2,)``, ``float32``): a velocity command in ``[-1, 1]^2``.
    One call to :meth:`step` advances every live agent by one simulation tick.
    """

    metadata = {"name": "cooperative_tracking_v0", "render_modes": []}

    def __init__(
        self,
        *,
        max_cycles: int = 50,
        sensor_range: float = 1.25,
        dt: float = 0.1,
        world_limit: float = 2.0,
    ) -> None:
        if max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        if sensor_range <= 0 or dt <= 0 or world_limit <= 0:
            raise ValueError("sensor_range, dt, and world_limit must be positive")

        self.possible_agents = ["agent_0", "agent_1"]
        self.agents: list[str] = []
        self.max_cycles = max_cycles
        self.sensor_range = np.float32(sensor_range)
        self.dt = np.float32(dt)
        self.world_limit = np.float32(world_limit)
        self._observation_spaces = {
            agent: gymnasium.spaces.Box(
                low=np.full(7, -np.inf, dtype=np.float32),
                high=np.full(7, np.inf, dtype=np.float32),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }
        self._action_spaces = {
            agent: gymnasium.spaces.Box(
                low=-np.ones(2, dtype=np.float32),
                high=np.ones(2, dtype=np.float32),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }
        self.np_random: np.random.Generator | None = None
        self._agent_positions = np.zeros((2, 2), dtype=np.float32)
        self._agent_velocities = np.zeros((2, 2), dtype=np.float32)
        self._target_position = np.zeros(2, dtype=np.float32)
        self._target_velocity = np.zeros(2, dtype=np.float32)
        self._cycle = 0

    def observation_space(self, agent: str) -> gymnasium.spaces.Box:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> gymnasium.spaces.Box:
        return self._action_spaces[agent]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        del options
        self.np_random = np.random.default_rng(seed)
        self.agents = list(self.possible_agents)
        self._cycle = 0
        self._agent_positions = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        self._agent_velocities.fill(0.0)
        self._target_position = self.np_random.uniform(
            low=-0.75, high=0.75, size=2
        ).astype(np.float32)
        self._target_velocity = np.array([0.35, -0.2], dtype=np.float32)
        return self._observations_and_infos()

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            raise RuntimeError("step() called after the episode ended; call reset()")
        if set(actions) != set(self.agents):
            raise ValueError(f"actions must contain exactly {self.agents}")

        for index, agent in enumerate(self.agents):
            action = np.asarray(actions[agent], dtype=np.float32)
            if not self.action_space(agent).contains(action):
                raise ValueError(
                    f"invalid action for {agent}: expected shape (2,) in [-1, 1]"
                )
            self._agent_velocities[index] = action
            self._agent_positions[index] += action * self.dt
        self._target_position += self._target_velocity * self.dt
        self._target_position = np.clip(
            self._target_position, -self.world_limit, self.world_limit
        )
        self._cycle += 1

        distances = np.linalg.norm(
            self._agent_positions - self._target_position, axis=1
        )
        rewards = {
            agent: float(-distances[index]) for index, agent in enumerate(self.agents)
        }
        terminated = {agent: False for agent in self.agents}
        truncated = {agent: self._cycle >= self.max_cycles for agent in self.agents}
        observations, infos = self._observations_and_infos()
        if all(truncated.values()):
            self.agents = []
        return observations, rewards, terminated, truncated, infos

    def close(self) -> None:
        """Release resources (the toy environment owns no external resources)."""

    def _observations_and_infos(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        observations: dict[str, np.ndarray] = {}
        infos: dict[str, dict[str, Any]] = {}
        ground_truth = np.concatenate(
            [
                self._target_position,
                self._target_velocity,
                self._agent_positions.ravel(),
            ]
        ).astype(np.float32)
        for index, agent in enumerate(self.agents):
            relative_target = self._target_position - self._agent_positions[index]
            visible = float(np.linalg.norm(relative_target) <= self.sensor_range)
            if not visible:
                relative_target = np.zeros(2, dtype=np.float32)
            observation = np.concatenate(
                [
                    self._agent_positions[index],
                    self._agent_velocities[index],
                    relative_target,
                    np.array([visible], dtype=np.float32),
                ]
            ).astype(np.float32)
            observations[agent] = observation
            infos[agent] = {
                "cycle": self._cycle,
                "target_visible": bool(visible),
                "ground_truth_state": ground_truth.copy(),
            }
        return observations, infos
