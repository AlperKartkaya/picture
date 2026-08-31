import numpy as np
import pytest

from predictive_comm.data import TrajectoryBatch, collect_tracking_trajectories
from predictive_comm.evaluation import evaluate_structured_communication


def test_structured_baseline_has_zero_error_and_explicit_payload_cost() -> None:
    trajectories = collect_tracking_trajectories(
        episodes=8,
        horizon=12,
        seed=2,
        environment={"sensor_range": 0.6},
    )

    comparison = evaluate_structured_communication(trajectories)
    no_comm = comparison.baseline("B0 no communication")
    structured = comparison.baseline("B2 ideal structured state")

    assert comparison.sender_only_steps > 0
    assert structured.message_bytes == 16
    assert structured.messages_sent == trajectories.num_episodes * trajectories.horizon
    assert structured.total_bytes == structured.message_bytes * structured.messages_sent
    assert structured.complementary_position_mae == pytest.approx(0.0)
    assert no_comm.complementary_position_mae > structured.complementary_position_mae
    assert no_comm.position_mae > structured.position_mae


def test_communication_comparison_is_deterministic() -> None:
    first = collect_tracking_trajectories(
        episodes=4, horizon=7, seed=8, environment={"sensor_range": 0.6}
    )
    second = collect_tracking_trajectories(
        episodes=4, horizon=7, seed=8, environment={"sensor_range": 0.6}
    )

    first_result = evaluate_structured_communication(first)
    second_result = evaluate_structured_communication(second)

    assert first_result.to_dict() == second_result.to_dict()


def test_communication_comparison_validates_agent_indices() -> None:
    trajectories = TrajectoryBatch(
        observations=np.zeros((1, 1, 1, 7), dtype=np.float32),
        actions=np.zeros((1, 1, 1, 2), dtype=np.float32),
        next_observations=np.zeros((1, 1, 1, 7), dtype=np.float32),
        ground_truth_state=np.zeros((1, 1, 8), dtype=np.float32),
        visibility=np.zeros((1, 1, 1), dtype=bool),
    )

    with pytest.raises(ValueError, match="at least two agents"):
        evaluate_structured_communication(trajectories)
