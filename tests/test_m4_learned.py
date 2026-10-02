from __future__ import annotations

import numpy as np

from predictive_comm.data import collect_tracking_trajectories
from predictive_comm.evaluation import (
    ReceiverConditionedMessageModel,
    evaluate_m4_learned_communication,
)


def test_receiver_conditioned_message_model_shapes() -> None:
    import torch

    model = ReceiverConditionedMessageModel(latent_dim=8, message_dim=5)
    context = torch.zeros(3, 4, 9)
    latent = torch.zeros(3, 4, 8)
    message = model.compose_message(context, latent)
    assert message.shape == (3, 4, 5)
    assert model.predict_from_message(context, message).shape == (3, 4, 2)


def test_m4_adds_equal_cost_message_and_ablation_evidence() -> None:
    trajectories = collect_tracking_trajectories(
        episodes=32,
        horizon=16,
        seed=0,
        environment={"sensor_range": 0.6, "dt": 0.1, "world_limit": 2.0},
    )
    evaluation = evaluate_m4_learned_communication(
        trajectories,
        embedding_dim=8,
        latent_dim=8,
        world_model_epochs=2,
        fusion_epochs=10,
        seed=0,
    )
    comparison = evaluation.comparison
    assert comparison.baseline("B5 explicit innovation/residual").message_bytes == 8
    assert (
        comparison.baseline("B6 receiver-conditioned learned message").message_bytes
        == comparison.baseline("B4 fixed learned bottleneck").message_bytes
        == 28
    )
    assert comparison.receiver_context_assumption.startswith("B5/B6 use")
    for values in comparison.message_analysis.values():
        if isinstance(values, dict) and "position_mae" in values:
            assert np.isfinite(values["position_mae"])


def test_m4_evaluation_is_deterministic() -> None:
    trajectories = collect_tracking_trajectories(
        episodes=32,
        horizon=12,
        seed=3,
        environment={"sensor_range": 0.6, "dt": 0.1, "world_limit": 2.0},
    )
    kwargs = dict(
        trajectories=trajectories,
        embedding_dim=8,
        latent_dim=8,
        world_model_epochs=2,
        fusion_epochs=6,
        seed=3,
    )
    first = evaluate_m4_learned_communication(**kwargs).comparison.to_dict()
    second = evaluate_m4_learned_communication(**kwargs).comparison.to_dict()
    first_values = [item["complementary_position_mae"] for item in first["baselines"]]
    second_values = [item["complementary_position_mae"] for item in second["baselines"]]
    assert np.allclose(first_values, second_values, equal_nan=True)
