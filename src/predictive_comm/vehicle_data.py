"""Trajectory contract for the scripted MPE2 neighborhood fixture."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import numpy as np

from .envs.neighborhood import SCENARIO_IDS, NeighborhoodWorld, validate_horizon_steps


@dataclass(frozen=True)
class NeighborhoodBatch:
    """Recorded road-scene states; future targets never enter observations."""

    observations: np.ndarray
    actions: np.ndarray
    targets: np.ndarray
    visibility: np.ndarray
    ego_positions: np.ndarray
    object_positions: np.ndarray
    object_velocities: np.ndarray
    episode_seeds: np.ndarray
    scenario_ids: np.ndarray
    blocker_bounds: np.ndarray
    horizon_steps: tuple[int, ...] = (2, 4, 8)
    dt: float = 0.25
    coordinate_scale: float = 20.0

    def __post_init__(self) -> None:
        steps = validate_horizon_steps(self.horizon_steps)
        object.__setattr__(self, "horizon_steps", steps)
        if not np.isfinite((self.dt, self.coordinate_scale)).all():
            raise ValueError("dt and coordinate_scale must be finite")
        if self.dt <= 0 or self.coordinate_scale <= 0:
            raise ValueError("dt and coordinate_scale must be positive")
        if self.observations.ndim != 4 or self.observations.shape[2:] != (2, 16):
            raise ValueError("observations must have shape [episodes, time, 2, 16]")
        episodes, time = self.observations.shape[:2]
        expected = {
            "actions": (episodes, time, 2, 2),
            "targets": (episodes, time, 3, len(steps), 2),
            "visibility": (episodes, time, 2, 3),
            "ego_positions": (episodes, time, 2, 2),
            "object_positions": (episodes, time, 3, 2),
            "object_velocities": (episodes, time, 3, 2),
            "episode_seeds": (episodes,),
            "scenario_ids": (episodes,),
            "blocker_bounds": (episodes, 4),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        numeric = (
            self.observations,
            self.actions,
            self.targets,
            self.ego_positions,
            self.object_positions,
            self.object_velocities,
            self.blocker_bounds,
        )
        if not all(np.issubdtype(array.dtype, np.number) for array in numeric):
            raise ValueError("trajectory arrays must be numeric")
        if not all(array.dtype == np.float32 for array in numeric):
            raise ValueError("trajectory arrays must have float32 dtype")
        if not all(np.isfinite(array).all() for array in numeric):
            raise ValueError("trajectory arrays must contain only finite values")
        if self.visibility.dtype != np.bool_:
            raise ValueError("visibility must have bool dtype")
        if not np.issubdtype(self.episode_seeds.dtype, np.integer):
            raise ValueError("episode_seeds must have integer dtype")
        if not np.issubdtype(self.scenario_ids.dtype, np.str_):
            raise ValueError("scenario_ids must have string dtype")
        if any(scenario not in SCENARIO_IDS for scenario in self.scenario_ids):
            raise ValueError("scenario_ids contains an unknown scenario")

    @property
    def num_episodes(self) -> int:
        return self.observations.shape[0]

    @property
    def horizon(self) -> int:
        return self.observations.shape[1]

    @property
    def num_objects(self) -> int:
        return 3

    @property
    def num_agents(self) -> int:
        return 2

    @property
    def blockers(self) -> np.ndarray:
        return self.blocker_bounds

    def save(self, path: str | PathLike[str]) -> None:
        np.savez_compressed(
            path,
            observations=self.observations,
            actions=self.actions,
            targets=self.targets,
            visibility=self.visibility,
            ego_positions=self.ego_positions,
            object_positions=self.object_positions,
            object_velocities=self.object_velocities,
            episode_seeds=self.episode_seeds,
            scenario_ids=self.scenario_ids,
            blocker_bounds=self.blocker_bounds,
            horizon_steps=np.asarray(self.horizon_steps, dtype=np.int64),
            dt=np.asarray(self.dt),
            coordinate_scale=np.asarray(self.coordinate_scale),
        )

    @classmethod
    def load(cls, path: str | PathLike[str]) -> NeighborhoodBatch:
        with np.load(path, allow_pickle=False) as arrays:
            return cls(
                observations=arrays["observations"],
                actions=arrays["actions"],
                targets=arrays["targets"],
                visibility=arrays["visibility"],
                ego_positions=arrays["ego_positions"],
                object_positions=arrays["object_positions"],
                object_velocities=arrays["object_velocities"],
                episode_seeds=arrays["episode_seeds"],
                scenario_ids=arrays["scenario_ids"],
                blocker_bounds=arrays["blocker_bounds"],
                horizon_steps=tuple(int(x) for x in arrays["horizon_steps"]),
                dt=float(arrays["dt"]),
                coordinate_scale=float(arrays["coordinate_scale"]),
            )


def collect_neighborhood_trajectories(
    *,
    episodes: int = 16,
    horizon: int = 32,
    seed: int = 0,
    dt: float = 0.25,
    horizon_steps: tuple[int, ...] = (2, 4, 8),
    sensor_range: float = 18.0,
) -> NeighborhoodBatch:
    """Collect scripted trajectories and recorded multi-horizon targets."""
    if not isinstance(episodes, (int, np.integer)) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if not isinstance(horizon, (int, np.integer)) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    steps = validate_horizon_steps(horizon_steps)
    env = NeighborhoodWorld(dt=dt, sensor_range=sensor_range)
    total_states = horizon + max(steps)
    buffers: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "observations",
            "actions",
            "visibility",
            "ego_positions",
            "object_positions",
            "object_velocities",
        )
    }
    blockers: list[np.ndarray] = []
    scenario_ids: list[str] = []
    episode_seeds = np.arange(seed, seed + episodes, dtype=np.int64)

    for episode, episode_seed in enumerate(episode_seeds):
        scenario_id = SCENARIO_IDS[episode % len(SCENARIO_IDS)]
        env.reset(seed=int(episode_seed), scenario_id=scenario_id)
        recorded = {name: [] for name in buffers}
        for time in range(total_states):
            observation, visibility = env.observation()
            recorded["observations"].append(observation)
            recorded["actions"].append(env.actions)
            recorded["visibility"].append(visibility)
            recorded["ego_positions"].append(env.ego_positions)
            recorded["object_positions"].append(env.object_positions)
            recorded["object_velocities"].append(env.object_velocities)
            if time + 1 < total_states:
                env.step()
        for name in buffers:
            buffers[name].append(np.stack(recorded[name]))
        blockers.append(env.blocker_bounds.copy())
        scenario_ids.append(scenario_id)

    all_objects = np.stack(buffers["object_positions"])
    targets = (
        np.stack(
            [all_objects[:, offset : offset + horizon] for offset in steps], axis=3
        )
        / env.coordinate_scale
    )
    return NeighborhoodBatch(
        observations=np.stack(buffers["observations"])[:, :horizon].astype(np.float32),
        actions=np.stack(buffers["actions"])[:, :horizon].astype(np.float32),
        targets=targets.astype(np.float32),
        visibility=np.stack(buffers["visibility"])[:, :horizon],
        ego_positions=np.stack(buffers["ego_positions"])[:, :horizon].astype(
            np.float32
        ),
        object_positions=all_objects[:, :horizon].astype(np.float32),
        object_velocities=np.stack(buffers["object_velocities"])[:, :horizon].astype(
            np.float32
        ),
        episode_seeds=episode_seeds,
        scenario_ids=np.asarray(scenario_ids),
        blocker_bounds=np.stack(blockers).astype(np.float32),
        horizon_steps=steps,
        dt=dt,
        coordinate_scale=env.coordinate_scale,
    )
