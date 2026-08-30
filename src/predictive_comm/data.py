"""Trajectory collection and the M1 trajectory tensor contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .envs import CooperativeTrackingEnv


@dataclass(frozen=True)
class TrajectoryBatch:
    """Fixed-length trajectories collected without reinforcement learning.

    Shapes are ``[episodes, time, agents, features]`` unless noted otherwise.
    ``observations[:, t]`` and ``actions[:, t]`` produce the transition whose
    target is ``next_observations[:, t]``. Ground truth and visibility are
    diagnostics, not inputs to the local predictor.
    """

    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    ground_truth_state: np.ndarray
    visibility: np.ndarray

    def __post_init__(self) -> None:
        if self.observations.ndim != 4:
            raise ValueError(
                "observations must have shape [episodes, time, agents, features]"
            )
        if self.actions.ndim != 4 or self.next_observations.ndim != 4:
            raise ValueError("actions and next_observations must be rank-4 arrays")
        if self.ground_truth_state.ndim != 3 or self.visibility.ndim != 3:
            raise ValueError("ground_truth_state and visibility must be rank-3 arrays")
        expected_prefix = self.observations.shape[:3]
        if self.actions.shape[:3] != expected_prefix:
            raise ValueError(
                "actions and observations disagree on episode/time/agent axes"
            )
        if self.next_observations.shape != self.observations.shape:
            raise ValueError("next_observations must match observations shape")
        if self.ground_truth_state.shape[:2] != self.observations.shape[:2]:
            raise ValueError("ground_truth_state must match episode/time axes")
        if self.visibility.shape != self.observations.shape[:3]:
            raise ValueError("visibility must match episode/time/agent axes")

    @property
    def num_episodes(self) -> int:
        return self.observations.shape[0]

    @property
    def horizon(self) -> int:
        return self.observations.shape[1]

    @property
    def num_agents(self) -> int:
        return self.observations.shape[2]

    def save(self, path: str) -> None:
        """Write a compressed NumPy artifact with named arrays."""
        np.savez_compressed(
            path,
            observations=self.observations,
            actions=self.actions,
            next_observations=self.next_observations,
            ground_truth_state=self.ground_truth_state,
            visibility=self.visibility,
        )

    @classmethod
    def load(cls, path: str) -> TrajectoryBatch:
        """Load an artifact written by :meth:`save`."""
        with np.load(path) as arrays:
            return cls(
                observations=arrays["observations"],
                actions=arrays["actions"],
                next_observations=arrays["next_observations"],
                ground_truth_state=arrays["ground_truth_state"],
                visibility=arrays["visibility"],
            )


def scripted_pursuit_actions(
    observations: dict[str, np.ndarray],
    *,
    agent_order: list[str],
    cycle: int,
) -> dict[str, np.ndarray]:
    """Produce deterministic actions from only each agent's local observation.

    Visible targets are pursued. When a target is not visible, each agent
    executes a small phase-shifted sweep. No communication or ground truth is
    consulted, making this suitable for M1 trajectory generation.
    """
    actions: dict[str, np.ndarray] = {}
    for index, agent in enumerate(agent_order):
        observation = observations[agent]
        if observation[6] > 0.5:
            action = np.clip(observation[4:6] * 1.5, -1.0, 1.0)
        else:
            angle = np.float32(0.15 * cycle + index * np.pi)
            action = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32) * 0.35
        actions[agent] = action.astype(np.float32)
    return actions


def collect_tracking_trajectories(
    *,
    episodes: int = 16,
    horizon: int = 32,
    seed: int = 0,
    policy: Literal["scripted_pursuit"] = "scripted_pursuit",
    environment: Mapping[str, Any] | None = None,
) -> TrajectoryBatch:
    """Collect fixed-length trajectories using a non-learning policy."""
    if episodes <= 0 or horizon <= 0:
        raise ValueError("episodes and horizon must be positive")
    if policy != "scripted_pursuit":
        raise ValueError(f"unsupported policy: {policy}")

    environment_kwargs = dict(environment or {})
    environment_kwargs.pop("name", None)
    environment_kwargs.pop("max_cycles", None)
    env = CooperativeTrackingEnv(max_cycles=horizon, **environment_kwargs)
    agent_order = list(env.possible_agents)
    observations_buffer: list[np.ndarray] = []
    actions_buffer: list[np.ndarray] = []
    next_observations_buffer: list[np.ndarray] = []
    ground_truth_buffer: list[np.ndarray] = []
    visibility_buffer: list[np.ndarray] = []

    try:
        for episode in range(episodes):
            observations, infos = env.reset(seed=seed + episode)
            episode_observations: list[np.ndarray] = []
            episode_actions: list[np.ndarray] = []
            episode_next_observations: list[np.ndarray] = []
            episode_ground_truth: list[np.ndarray] = []
            episode_visibility: list[np.ndarray] = []
            for cycle in range(horizon):
                actions = scripted_pursuit_actions(
                    observations, agent_order=agent_order, cycle=cycle
                )
                next_observations, _, _, _, next_infos = env.step(actions)
                episode_observations.append(
                    np.stack([observations[agent] for agent in agent_order])
                )
                episode_actions.append(
                    np.stack([actions[agent] for agent in agent_order])
                )
                episode_next_observations.append(
                    np.stack([next_observations[agent] for agent in agent_order])
                )
                episode_ground_truth.append(
                    infos[agent_order[0]]["ground_truth_state"].copy()
                )
                episode_visibility.append(
                    np.array(
                        [infos[agent]["target_visible"] for agent in agent_order],
                        dtype=bool,
                    )
                )
                observations, infos = next_observations, next_infos
            observations_buffer.append(np.stack(episode_observations))
            actions_buffer.append(np.stack(episode_actions))
            next_observations_buffer.append(np.stack(episode_next_observations))
            ground_truth_buffer.append(np.stack(episode_ground_truth))
            visibility_buffer.append(np.stack(episode_visibility))
    finally:
        env.close()

    return TrajectoryBatch(
        observations=np.stack(observations_buffer).astype(np.float32),
        actions=np.stack(actions_buffer).astype(np.float32),
        next_observations=np.stack(next_observations_buffer).astype(np.float32),
        ground_truth_state=np.stack(ground_truth_buffer).astype(np.float32),
        visibility=np.stack(visibility_buffer),
    )
