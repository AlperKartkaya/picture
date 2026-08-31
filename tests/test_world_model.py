import numpy as np
import pytest
import torch

from predictive_comm.data import collect_tracking_trajectories
from predictive_comm.visualization import plot_rollout, tracking_scene_figure
from predictive_comm.world_models import LocalPredictiveGRU, prediction_loss


def test_gru_forward_and_rollout_shapes() -> None:
    trajectories = collect_tracking_trajectories(episodes=2, horizon=4, seed=3)
    model = LocalPredictiveGRU(encoder_dim=8, latent_dim=12)
    observations = torch.from_numpy(trajectories.observations)
    actions = torch.from_numpy(trajectories.actions)

    output = model(observations, actions)
    assert output.predictions.shape == (2, 4, 2, 7)
    assert output.latent.shape == (2, 4, 2, 12)
    rollout = model.predict_rollout(observations[:, 0], actions)
    assert rollout.shape == (2, 4, 2, 7)
    assert torch.isfinite(output.predictions).all()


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
    model = LocalPredictiveGRU(encoder_dim=8, latent_dim=12)
    from predictive_comm.training import train_world_model

    result = train_world_model(model, trajectories, epochs=3, learning_rate=1e-2)
    assert len(result.train_losses) == 3
    assert result.train_losses[-1] < result.train_losses[0]
    assert np.isfinite(result.validation_losses).all()
