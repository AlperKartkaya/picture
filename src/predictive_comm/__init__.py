"""Predictive communication between distributed world models."""

from .data import TrajectoryBatch, collect_tracking_trajectories
from .envs import CooperativeTrackingEnv, make_mpe2_reference_env
from .world_models import (
    LocalPredictiveGRU,
    ObservationEmbedding,
    WorldModelOutput,
    prediction_loss,
)

__version__ = "0.1.0"

__all__ = [
    "CooperativeTrackingEnv",
    "LocalPredictiveGRU",
    "ObservationEmbedding",
    "TrajectoryBatch",
    "WorldModelOutput",
    "collect_tracking_trajectories",
    "make_mpe2_reference_env",
    "prediction_loss",
]


def main() -> None:
    """Run the smallest package smoke test."""
    trajectories = collect_tracking_trajectories(episodes=2, horizon=4, seed=0)
    model = LocalPredictiveGRU()
    import torch

    output = model(
        torch.from_numpy(trajectories.observations),
        torch.from_numpy(trajectories.actions),
    )
    print(
        "predictive-comm smoke passed: "
        f"observations={tuple(trajectories.observations.shape)}, "
        f"embeddings={tuple(output.observation_embeddings.shape)}, "
        f"predictions={tuple(output.predictions.shape)}"
    )
