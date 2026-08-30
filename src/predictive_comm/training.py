"""Deterministic CPU-friendly training utilities for the M1 world model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .data import TrajectoryBatch
from .world_models import LocalPredictiveGRU, prediction_loss


@dataclass(frozen=True)
class TrainingResult:
    """Loss history and the held-out split used for a training run."""

    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    validation_start: int


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch for repeatable small experiments."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_world_model(
    model: LocalPredictiveGRU,
    trajectories: TrajectoryBatch,
    *,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    validation_fraction: float = 0.25,
    device: str = "cpu",
) -> TrainingResult:
    """Train with teacher forcing and a deterministic episode holdout."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if trajectories.num_episodes < 2:
        raise ValueError("at least two episodes are required for a validation split")

    validation_start = max(
        1, int(trajectories.num_episodes * (1.0 - validation_fraction))
    )
    if validation_start >= trajectories.num_episodes:
        validation_start = trajectories.num_episodes - 1
    observations = torch.from_numpy(trajectories.observations).to(device)
    actions = torch.from_numpy(trajectories.actions).to(device)
    targets = torch.from_numpy(trajectories.next_observations).to(device)
    train_slice = slice(0, validation_start)
    validation_slice = slice(validation_start, None)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_losses: list[float] = []
    validation_losses: list[float] = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_output = model(observations[train_slice], actions[train_slice])
        train_loss = prediction_loss(train_output.predictions, targets[train_slice])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_output = model(
                observations[validation_slice], actions[validation_slice]
            )
            validation_loss = prediction_loss(
                validation_output.predictions, targets[validation_slice]
            )
        train_losses.append(float(train_loss.detach().cpu()))
        validation_losses.append(float(validation_loss.detach().cpu()))

    return TrainingResult(
        train_losses=tuple(train_losses),
        validation_losses=tuple(validation_losses),
        validation_start=validation_start,
    )


def trajectory_tensors(
    trajectories: TrajectoryBatch, *, device: str = "cpu"
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert the project-owned NumPy contract to model-ready tensors."""
    return (
        torch.from_numpy(trajectories.observations).to(device),
        torch.from_numpy(trajectories.actions).to(device),
        torch.from_numpy(trajectories.next_observations).to(device),
    )
