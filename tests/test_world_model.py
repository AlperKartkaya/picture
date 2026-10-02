import numpy as np
import pytest
import torch

from predictive_comm.data import collect_tracking_trajectories
from predictive_comm.visualization import plot_rollout, tracking_scene_figure
from predictive_comm.world_models import LocalPredictiveGRU, prediction_loss


def test_gru_forward_and_rollout_shapes() -> None:
    trajectories = collect_tracking_trajectories(episodes=2, horizon=4, seed=3)
    model = LocalPredictiveGRU(embedding_dim=8, latent_dim=12)
    observations = torch.from_numpy(trajectories.observations)
    actions = torch.from_numpy(trajectories.actions)

    output = model(observations, actions)
    assert output.predictions.shape == (2, 4, 2, 7)
    assert output.latent.shape == (2, 4, 2, 12)
    assert output.embedding_pre_activations.shape == (2, 4, 2, 8)
    assert output.observation_embeddings.shape == (2, 4, 2, 8)
    assert output.recurrent_inputs.shape == (2, 4, 2, 10)
    rollout = model.predict_rollout(observations[:, 0], actions)
    assert rollout.shape == (2, 4, 2, 7)
    assert torch.isfinite(output.predictions).all()


def test_embedding_is_projection_then_relu_and_can_run_alone() -> None:
    model = LocalPredictiveGRU(embedding_dim=2, latent_dim=4)
    with torch.no_grad():
        model.observation_embedding.projection.weight.copy_(
            torch.tensor(
                [
                    [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            )
        )
        model.observation_embedding.projection.bias.zero_()

    observation = torch.tensor([[[[-0.5, 0.25, 0, 0, 0, 0, 0]]]])
    projected, expected_embedding = model.observation_embedding.forward_with_projection(
        observation
    )

    torch.testing.assert_close(projected, torch.tensor([[[[-0.75, 0.75]]]]))
    torch.testing.assert_close(
        model.embed_observations(observation), expected_embedding
    )
    torch.testing.assert_close(model.project_observations(observation), projected)
    torch.testing.assert_close(expected_embedding, torch.tensor([[[[0.0, 0.75]]]]))


def test_legacy_encoder_dim_keyword_still_constructs_same_shape() -> None:
    legacy_model = LocalPredictiveGRU(encoder_dim=8, latent_dim=12)
    current_model = LocalPredictiveGRU(embedding_dim=8, latent_dim=12)
    assert legacy_model.embedding_dim == 8
    assert legacy_model.encoder_dim == 8
    assert "encoder.0.weight" in legacy_model.state_dict()
    current_model.load_state_dict(legacy_model.state_dict())


def test_prediction_loss_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        prediction_loss(torch.zeros(2, 3), torch.zeros(2, 4))


def test_gru_rejects_wrong_feature_dimensions() -> None:
    model = LocalPredictiveGRU()
    observations = torch.zeros(1, 2, 1, 6)
    actions = torch.zeros(1, 2, 1, 2)
    with pytest.raises(ValueError, match="feature dimension"):
        model(observations, actions)


def test_rollout_plot_is_written(tmp_path) -> None:
    shape = (3, 2, 7)
    initial = np.zeros((2, 7), dtype=np.float32)
    actions = np.zeros((3, 2, 2), dtype=np.float32)
    actual = np.zeros(shape, dtype=np.float32)
    predicted = np.ones(shape, dtype=np.float32)

    output = plot_rollout(
        initial_observation=initial,
        actions=actions,
        actual_next_observations=actual,
        predicted_next_observations=predicted,
        output_path=tmp_path / "rollout.png",
    )
    assert output.exists()
    assert output.stat().st_size > 0


def test_tracking_scene_figure_has_one_axis_per_scene() -> None:
    observations = np.zeros((4, 2, 7), dtype=np.float32)
    ground_truth = np.zeros((4, 8), dtype=np.float32)

    figure = tracking_scene_figure(observations, ground_truth)

    assert len(figure.axes) == 1


def test_short_training_reduces_teacher_forced_loss() -> None:
    trajectories = collect_tracking_trajectories(episodes=4, horizon=6, seed=4)
    model = LocalPredictiveGRU(embedding_dim=8, latent_dim=12)
    from predictive_comm.training import train_world_model

    result = train_world_model(model, trajectories, epochs=3, learning_rate=1e-2)
    assert len(result.train_losses) == 3
    assert result.train_losses[-1] < result.train_losses[0]
    assert np.isfinite(result.validation_losses).all()
