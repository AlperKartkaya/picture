from pathlib import Path

import numpy as np

from predictive_comm.data import (
    TrajectoryBatch,
    collect_tracking_trajectories,
    scripted_pursuit_actions,
)


def test_collection_is_deterministic_and_matches_contract(tmp_path: Path) -> None:
    first = collect_tracking_trajectories(episodes=2, horizon=5, seed=17)
    second = collect_tracking_trajectories(episodes=2, horizon=5, seed=17)

    assert first.observations.shape == (2, 5, 2, 7)
    assert first.actions.shape == (2, 5, 2, 2)
    assert first.next_observations.shape == (2, 5, 2, 7)
    assert first.ground_truth_state.shape == (2, 5, 8)
    assert first.visibility.shape == (2, 5, 2)
    assert first.observations.dtype == np.float32
    assert first.visibility.dtype == bool
    np.testing.assert_array_equal(first.observations, second.observations)
    np.testing.assert_array_equal(first.actions, second.actions)
    np.testing.assert_array_equal(first.next_observations, second.next_observations)

    path = tmp_path / "trajectories.npz"
    first.save(path)
    restored = TrajectoryBatch.load(path)
    np.testing.assert_array_equal(restored.ground_truth_state, first.ground_truth_state)
    np.testing.assert_array_equal(restored.visibility, first.visibility)


def test_scripted_policy_uses_only_local_observation() -> None:
    observations = {
        "agent_0": np.array([-1, 0, 0, 0, 0.4, -0.2, 1], dtype=np.float32),
        "agent_1": np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    }
    actions = scripted_pursuit_actions(
        observations, agent_order=["agent_0", "agent_1"], cycle=0
    )

    np.testing.assert_allclose(actions["agent_0"], [0.6, -0.3])
    np.testing.assert_allclose(np.linalg.norm(actions["agent_1"]), 0.35)
