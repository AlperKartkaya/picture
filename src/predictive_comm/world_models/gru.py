"""Small local recurrent world model for the M1 milestone."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class WorldModelOutput(NamedTuple):
    """Predictions and recurrent states returned by :class:`LocalPredictiveGRU`."""

    predictions: Tensor
    latent: Tensor


class LocalPredictiveGRU(nn.Module):
    """Predict each agent's next observation from local history and actions.

    Inputs use the project-owned layout ``[batch, time, agents, features]``.
    The recurrent state is independent per agent: agents share parameters, but
    no information crosses between them until a future communication module is
    added. Training uses teacher forcing; :meth:`predict_rollout` is
    autoregressive and feeds predictions back as the next observation.
    """

    def __init__(
        self,
        *,
        observation_dim: int = 7,
        action_dim: int = 2,
        encoder_dim: int = 32,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        for name, value in {
            "observation_dim": observation_dim,
            "action_dim": action_dim,
            "encoder_dim": encoder_dim,
            "latent_dim": latent_dim,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.encoder_dim = encoder_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, encoder_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=encoder_dim + action_dim,
            hidden_size=latent_dim,
            batch_first=True,
        )
        self.prediction_head = nn.Linear(latent_dim, observation_dim)

    def forward(self, observations: Tensor, actions: Tensor) -> WorldModelOutput:
        """Return teacher-forced next-observation predictions and latent states."""
        self._validate_sequence_inputs(observations, actions)
        batch, time, agents, _ = observations.shape
        encoded = self.encoder(observations.reshape(batch * time * agents, -1))
        encoded = encoded.reshape(batch, time, agents, self.encoder_dim)
        recurrent_input = torch.cat([encoded, actions], dim=-1)
        recurrent_input = recurrent_input.permute(0, 2, 1, 3).reshape(
            batch * agents, time, self.encoder_dim + self.action_dim
        )
        recurrent_output, _ = self.gru(recurrent_input)
        latent = recurrent_output.reshape(batch, agents, time, self.latent_dim).permute(
            0, 2, 1, 3
        )
        predictions = self.prediction_head(latent)
        return WorldModelOutput(predictions=predictions, latent=latent)

    @torch.no_grad()
    def predict_rollout(self, initial_observations: Tensor, actions: Tensor) -> Tensor:
        """Autoregressively predict observations for a fixed action sequence.

        ``initial_observations`` has shape ``[batch, agents, observation_dim]``
        and ``actions`` has shape ``[batch, horizon, agents, action_dim]``.
        The returned tensor has shape ``[batch, horizon, agents, observation_dim]``.
        """
        if initial_observations.ndim != 3:
            raise ValueError(
                "initial_observations must have shape [batch, agents, features]"
            )
        if actions.ndim != 4:
            raise ValueError("actions must have shape [batch, time, agents, features]")
        if initial_observations.shape[0] != actions.shape[0]:
            raise ValueError("initial_observations and actions disagree on batch axis")
        if initial_observations.shape[1] != actions.shape[2]:
            raise ValueError("initial_observations and actions disagree on agent axis")
        if initial_observations.shape[-1] != self.observation_dim:
            raise ValueError("initial_observations has the wrong feature dimension")
        if actions.shape[-1] != self.action_dim:
            raise ValueError("actions has the wrong feature dimension")

        batch, _, agents, _ = actions.shape
        current = initial_observations
        hidden: Tensor | None = None
        predictions: list[Tensor] = []
        for cycle in range(actions.shape[1]):
            encoded = self.encoder(
                current.reshape(batch * agents, self.observation_dim)
            )
            recurrent_input = torch.cat(
                [encoded, actions[:, cycle].reshape(batch * agents, self.action_dim)],
                dim=-1,
            ).unsqueeze(1)
            recurrent_output, hidden = self.gru(recurrent_input, hidden)
            current = self.prediction_head(recurrent_output[:, 0]).reshape(
                batch, agents, self.observation_dim
            )
            predictions.append(current)
        return torch.stack(predictions, dim=1)

    def _validate_sequence_inputs(self, observations: Tensor, actions: Tensor) -> None:
        if observations.ndim != 4 or actions.ndim != 4:
            raise ValueError(
                "observations and actions must have shape "
                "[batch, time, agents, features]"
            )
        if observations.shape[:3] != actions.shape[:3]:
            raise ValueError(
                "observations and actions disagree on batch/time/agent axes"
            )
        if observations.shape[-1] != self.observation_dim:
            raise ValueError("observations has the wrong feature dimension")
        if actions.shape[-1] != self.action_dim:
            raise ValueError("actions has the wrong feature dimension")


def prediction_loss(predictions: Tensor, targets: Tensor) -> Tensor:
    """Mean-squared next-observation prediction loss."""
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have identical shapes")
    return F.mse_loss(predictions, targets)
