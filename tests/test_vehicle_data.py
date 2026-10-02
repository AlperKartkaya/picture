import numpy as np
import pytest

from predictive_comm.envs.neighborhood import segment_intersects_aabb
from predictive_comm.vehicle_data import (
    NeighborhoodBatch,
    collect_neighborhood_trajectories,
)


def test_neighborhood_batch_is_deterministic_and_round_trips(tmp_path) -> None:
    first = collect_neighborhood_trajectories(episodes=4, horizon=12, seed=17)
    second = collect_neighborhood_trajectories(episodes=4, horizon=12, seed=17)
    assert first.observations.shape == (4, 12, 2, 16)
    assert first.actions.shape == (4, 12, 2, 2)
    assert first.targets.shape == (4, 12, 3, 3, 2)
    assert first.visibility.shape == (4, 12, 2, 3)
    assert first.num_episodes == 4
    assert first.horizon == 12
    assert first.num_agents == 2
    assert first.num_objects == 3
    for name in (
        "observations",
        "actions",
        "targets",
        "visibility",
        "ego_positions",
        "object_positions",
        "object_velocities",
        "blocker_bounds",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))

    path = tmp_path / "neighborhood.npz"
    first.save(path)
    loaded = NeighborhoodBatch.load(path)
    np.testing.assert_array_equal(loaded.observations, first.observations)
    np.testing.assert_array_equal(loaded.targets, first.targets)
    np.testing.assert_array_equal(loaded.scenario_ids, first.scenario_ids)


def test_targets_are_recorded_future_states_and_hidden_slots_are_zero() -> None:
    batch = collect_neighborhood_trajectories(
        episodes=4, horizon=10, seed=3, horizon_steps=(2, 4)
    )
    longer = collect_neighborhood_trajectories(
        episodes=4, horizon=14, seed=3, horizon_steps=(2, 4)
    )
    np.testing.assert_array_equal(batch.observations, longer.observations[:, :10])
    np.testing.assert_array_equal(
        batch.object_positions, longer.object_positions[:, :10]
    )
    for target_index, offset in enumerate(batch.horizon_steps):
        np.testing.assert_allclose(
            batch.targets[..., target_index, :] * batch.coordinate_scale,
            longer.object_positions[:, offset : offset + batch.horizon],
            atol=1e-6,
        )

    for object_index in range(3):
        relative = batch.observations[..., 7 + object_index * 3 : 9 + object_index * 3]
        hidden = ~batch.visibility[..., object_index]
        assert np.all(relative[hidden] == 0.0)
    assert batch.observations.shape[-1] == 7 + 3 * 3


def test_scenario_visibility_is_generated_by_range_and_occlusion() -> None:
    batch = collect_neighborhood_trajectories(episodes=4, horizon=2, seed=0)
    assert list(batch.scenario_ids) == [
        "occluded_crossing",
        "receiver_visible",
        "irrelevant_motion",
        "sender_blind",
    ]
    assert not batch.visibility[0, 0, 0, 0]
    assert batch.visibility[0, 0, 1, 0]
    assert batch.visibility[1, 0, 0, 0]
    assert not batch.visibility[3, 0, 1, 0]
    assert batch.visibility[3, 0, 0, 0]

    blocker = batch.blocker_bounds[0]
    assert segment_intersects_aabb(
        batch.ego_positions[0, 0, 0], batch.object_positions[0, 0, 0], blocker
    )
    assert not segment_intersects_aabb(
        batch.ego_positions[0, 0, 1], batch.object_positions[0, 0, 0], blocker
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"episodes": 0},
        {"episodes": 1.5},
        {"horizon": 0},
        {"dt": float("nan")},
        {"sensor_range": float("inf")},
        {"horizon_steps": ()},
        {"horizon_steps": (4, 2)},
        {"horizon_steps": (2.5, 4)},
    ],
)
def test_invalid_collection_arguments_fail(kwargs) -> None:
    with pytest.raises(ValueError):
        collect_neighborhood_trajectories(**kwargs)
