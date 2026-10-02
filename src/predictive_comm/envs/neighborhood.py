"""Deterministic road-scene particles built on MPE2's physics core.

MPE2 (MIT) owns particle integration through :class:`World`.  This module
only supplies scripted desired velocities and neighborhood visibility geometry;
it does not model steering, tires, collisions, or autonomous-driving control.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from mpe2._mpe_utils.core import Action, Agent, World

SCENARIO_IDS = (
    "occluded_crossing",
    "receiver_visible",
    "irrelevant_motion",
    "sender_blind",
)


def segment_intersects_aabb(
    start: np.ndarray, end: np.ndarray, bounds: np.ndarray
) -> bool:
    """Return whether a closed 2-D segment intersects ``[x,z,half_x,half_z]``."""
    center = bounds[:2]
    half_size = bounds[2:]
    lower, upper = center - half_size, center + half_size
    direction = end - start
    t_min, t_max = 0.0, 1.0
    for axis in range(2):
        if abs(float(direction[axis])) < 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        first = float((lower[axis] - start[axis]) / direction[axis])
        second = float((upper[axis] - start[axis]) / direction[axis])
        near, far = sorted((first, second))
        t_min = max(t_min, near)
        t_max = min(t_max, far)
        if t_min > t_max:
            return False
    return bool(np.clip(t_max, 0.0, 1.0) >= np.clip(t_min, 0.0, 1.0))


class NeighborhoodWorld:
    """Two scripted vehicle particles and three pedestrian particles."""

    num_agents = 2
    num_objects = 3

    def __init__(
        self,
        *,
        dt: float = 0.25,
        sensor_range: float = 18.0,
        coordinate_scale: float = 20.0,
    ) -> None:
        if not np.isfinite((dt, sensor_range, coordinate_scale)).all():
            raise ValueError("dt, sensor_range, and coordinate_scale must be finite")
        if dt <= 0 or sensor_range <= 0 or coordinate_scale <= 0:
            raise ValueError("dt, sensor_range, and coordinate_scale must be positive")
        self.dt = float(dt)
        self.sensor_range = float(sensor_range)
        self.coordinate_scale = float(coordinate_scale)
        self.world = World()
        self.world.dt = self.dt
        self.world.damping = 0.0
        self.world.dim_c = 0
        self._entities = [self._make_agent(f"vehicle_{i}") for i in range(2)] + [
            self._make_agent(f"pedestrian_{i}") for i in range(3)
        ]
        self.world.agents = self._entities
        self._desired = np.zeros((5, 2), dtype=np.float64)
        for index, agent in enumerate(self._entities):
            agent.action_callback = self._scripted_action(index)
        self.rng = np.random.default_rng(0)
        self.scenario_id = SCENARIO_IDS[0]
        self.blocker_bounds = np.array([-5.0, -1.2, 2.4, 1.15], dtype=np.float32)
        self.cycle = 0

    @staticmethod
    def _make_agent(name: str) -> Agent:
        agent = Agent()
        agent.name = name
        agent.silent = True
        agent.collide = False
        agent.size = 0.2
        agent.state.p_pos = np.zeros(2, dtype=np.float64)
        agent.state.p_vel = np.zeros(2, dtype=np.float64)
        return agent

    def _scripted_action(self, index: int):
        def callback(agent: Agent, world: World) -> Action:
            action = Action()
            action.u = (self._desired[index] - agent.state.p_vel) / world.dt
            action.c = np.empty(0, dtype=np.float64)
            return action

        return callback

    def reset(self, *, seed: int, scenario_id: str) -> None:
        if scenario_id not in SCENARIO_IDS:
            raise ValueError(f"unknown scenario_id: {scenario_id}")
        self.rng = np.random.default_rng(seed)
        self.scenario_id = scenario_id
        self.cycle = 0

        positions = np.array(
            [
                [-13.0, 2.1],
                [2.1, -12.0],
                [-1.8, -6.0],
                [8.0, 7.0],
                [-10.0, -8.0],
            ],
            dtype=np.float64,
        )
        positions[:2] += self.rng.uniform(-0.25, 0.25, size=(2, 2))
        positions[3:] += self.rng.uniform(-1.0, 1.0, size=(2, 2))
        desired = np.array(
            [
                [self.rng.uniform(0.9, 1.1), 0.0],
                [0.0, self.rng.uniform(0.9, 1.1)],
                [0.0, self.rng.uniform(0.58, 0.72)],
                [-0.3, 0.12],
                [0.15, 0.3],
            ],
            dtype=np.float64,
        )

        if scenario_id == "receiver_visible":
            positions[2] = [-4.0, 4.0] + self.rng.uniform(-0.2, 0.2, size=2)
            self.blocker_bounds = np.array([10.0, -9.0, 1.6, 1.0], dtype=np.float32)
        elif scenario_id == "irrelevant_motion":
            positions[2] = [-2.0, -5.0] + self.rng.uniform(-0.2, 0.2, size=2)
            desired[2] = [-self.rng.uniform(0.5, 0.7), 0.0]
            self.blocker_bounds = np.array([-5.0, -1.2, 2.4, 1.15], dtype=np.float32)
        elif scenario_id == "sender_blind":
            self.blocker_bounds = np.array([0.15, -9.0, 1.35, 0.85], dtype=np.float32)
        else:
            self.blocker_bounds = np.array([-5.0, -1.2, 2.4, 1.15], dtype=np.float32)
        self.blocker_bounds[:2] += self.rng.uniform(-0.08, 0.08, size=2)
        self._desired[:] = desired
        for entity, position, velocity in zip(
            self._entities, positions, self._desired, strict=True
        ):
            entity.state.p_pos = position.copy()
            entity.state.p_vel = velocity.copy()

    @property
    def ego_positions(self) -> np.ndarray:
        return np.stack([entity.state.p_pos for entity in self._entities[:2]])

    @property
    def ego_velocities(self) -> np.ndarray:
        return np.stack([entity.state.p_vel for entity in self._entities[:2]])

    @property
    def object_positions(self) -> np.ndarray:
        return np.stack([entity.state.p_pos for entity in self._entities[2:]])

    @property
    def object_velocities(self) -> np.ndarray:
        return np.stack([entity.state.p_vel for entity in self._entities[2:]])

    @property
    def actions(self) -> np.ndarray:
        """Current scripted vehicle desired velocities in metres per second."""
        return self._desired[:2].copy()

    def visibility(self) -> np.ndarray:
        visible = np.zeros((2, 3), dtype=bool)
        for agent_index, ego in enumerate(self.ego_positions):
            for object_index, position in enumerate(self.object_positions):
                in_range = np.linalg.norm(position - ego) <= self.sensor_range
                blocked = segment_intersects_aabb(ego, position, self.blocker_bounds)
                visible[agent_index, object_index] = in_range and not blocked
        return visible

    def observation(self) -> tuple[np.ndarray, np.ndarray]:
        visibility = self.visibility()
        routes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        observations = np.zeros((2, 16), dtype=np.float32)
        for agent_index in range(2):
            ego = self.ego_positions[agent_index]
            velocity = self.ego_velocities[agent_index]
            green = float((self.cycle // 16 + agent_index) % 2 == 0)
            observations[agent_index, :7] = np.concatenate(
                [
                    ego / self.coordinate_scale,
                    velocity / self.coordinate_scale,
                    [green],
                    routes[agent_index],
                ]
            )
            for object_index, position in enumerate(self.object_positions):
                start = 7 + object_index * 3
                if visibility[agent_index, object_index]:
                    observations[agent_index, start : start + 2] = (
                        position - ego
                    ) / self.coordinate_scale
                    observations[agent_index, start + 2] = 1.0
        return observations, visibility

    def step(self) -> None:
        self.world.step()
        self.cycle += 1
        if self.cycle % 8 == 0:
            jitter = self.rng.normal(0.0, 0.12, size=(3, 2))
            self._desired[2:] += jitter
            speeds = np.linalg.norm(self._desired[2:], axis=1, keepdims=True)
            self._desired[2:] *= np.minimum(0.8 / np.maximum(speeds, 1e-8), 1.0)
        for index, entity in enumerate(self._entities[2:], start=2):
            predicted = entity.state.p_pos + self._desired[index] * self.dt
            outside = np.abs(predicted) > 18.0
            self._desired[index, outside] *= -1.0


def validate_horizon_steps(horizon_steps: Sequence[int]) -> tuple[int, ...]:
    if any(not isinstance(step, (int, np.integer)) for step in horizon_steps):
        raise ValueError("horizon_steps must contain integers")
    steps = tuple(int(step) for step in horizon_steps)
    if not steps or any(step <= 0 for step in steps):
        raise ValueError("horizon_steps must contain positive integers")
    if len(set(steps)) != len(steps) or steps != tuple(sorted(steps)):
        raise ValueError("horizon_steps must be unique and increasing")
    return steps
