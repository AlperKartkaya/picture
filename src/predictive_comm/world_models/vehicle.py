"""Learned local predictive states and receiver-conditioned object messages.

Inputs are vector detections, not camera/LiDAR features. Every GRU stream is
local; future simulator states are loss targets only. Fusion is a per-tick
object-state update, not feedback into the next local GRU step.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .gru import LocalPredictiveGRU


class VehicleOutput(NamedTuple):
    embeddings: Tensor
    latent: Tensor
    object_states: Tensor
    predictions: Tensor


class VehicleWorldModel(nn.Module):
    """16-vector -> 24 embedding -> independent GRU48 -> 3 states16 -> futures."""

    def __init__(self, *, num_objects: int = 3, num_horizons: int = 3) -> None:
        super().__init__()
        if num_objects != 3 or num_horizons <= 0:
            raise ValueError(
                "the neighborhood contract has three objects and positive horizons"
            )
        self.local = LocalPredictiveGRU(
            observation_dim=16, action_dim=2, embedding_dim=24, latent_dim=48
        )
        # Vehicle supervision replaces the historical next-observation decoder.
        self.local.prediction_head = nn.Identity()
        self.object_projection = nn.Linear(48, num_objects * 16)
        self.forecast = nn.Linear(16, num_horizons * 2)
        self.num_objects = num_objects
        self.num_horizons = num_horizons

    def forward(self, observations: Tensor, actions: Tensor) -> VehicleOutput:
        local = self.local(observations, actions)
        states = self.object_projection(local.latent).reshape(
            *local.latent.shape[:-1], self.num_objects, 16
        )
        predictions = self.predict(states)
        return VehicleOutput(
            local.observation_embeddings, local.latent, states, predictions
        )

    def predict(self, states: Tensor) -> Tensor:
        return self.forecast(states).reshape(*states.shape[:-1], self.num_horizons, 2)


class ReceiverFusion(nn.Module):
    """Residual update of learned receiver object states before a shared head."""

    def __init__(self, payload_dim: int) -> None:
        super().__init__()
        self.update = nn.Sequential(
            nn.Linear(16 + 16 + payload_dim + 3 + 3, 48),
            nn.ReLU(),
            nn.Linear(48, 16),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(
        self, states: Tensor, context: Tensor, payload: Tensor, selected: Tensor
    ) -> Tensor:
        n = states.shape[-2]
        identity = torch.eye(n, device=states.device).expand(*states.shape[:-2], n, n)

        def expanded(value):
            return value.unsqueeze(-2).expand(*states.shape[:-2], n, value.shape[-1])

        inputs = torch.cat(
            [
                states,
                expanded(context),
                expanded(payload),
                expanded(selected),
                identity,
            ],
            dim=-1,
        )
        return states + self.update(inputs)


class VehicleCommunicator(nn.Module):
    """B0–B6 use a learned state-fusion stage; B6 hard-selects one object token."""

    PAYLOAD_DIMS = {
        "none": 8,
        "raw": 16,
        "structured": 18,
        "full": 48,
        "bottleneck": 8,
        "innovation": 6,
        "conditioned": 8,
    }

    def __init__(self, method: str, *, first_horizon_seconds: float = 0.5) -> None:
        super().__init__()
        if method not in self.PAYLOAD_DIMS:
            raise ValueError(f"unknown method: {method}")
        if not math.isfinite(first_horizon_seconds) or first_horizon_seconds <= 0:
            raise ValueError("first forecast horizon must be finite and positive")
        self.first_horizon_seconds = first_horizon_seconds
        self.method = method
        self.fusion = ReceiverFusion(self.PAYLOAD_DIMS[method])
        if method == "bottleneck":
            self.encoder = nn.Sequential(nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 8))
        if method == "conditioned":
            self.selector = nn.Sequential(
                nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)
            )
            self.encoder = nn.Sequential(nn.Linear(32, 48), nn.ReLU(), nn.Linear(48, 8))

    def message(
        self,
        sender_states: Tensor,
        context: Tensor,
        observations: Tensor,
        tracks: Tensor,
    ) -> tuple[Tensor, Tensor]:
        prefix = sender_states.shape[:-2]
        selected = sender_states.new_zeros(*prefix, 3)
        method = self.method
        if method == "conditioned":
            inputs = torch.cat(
                [sender_states, context.unsqueeze(-2).expand(*prefix, 3, 16)], dim=-1
            )
            probabilities = self.selector(inputs).squeeze(-1).softmax(-1)
            hard = F.one_hot(probabilities.argmax(-1), 3).to(probabilities.dtype)
            # Straight-through selection: one object token at train and test time.
            selected = (
                hard + probabilities - probabilities.detach() if self.training else hard
            )
            payload = (self.encoder(inputs) * selected.unsqueeze(-1)).sum(-2)
        elif method == "bottleneck":
            payload = self.encoder(sender_states.flatten(-2))
        elif method == "full":
            payload = sender_states.flatten(-2)
        elif method == "raw":
            payload = observations
        elif method == "structured":
            payload = tracks.flatten(-2)
        elif method == "innovation":
            # Explicit receiver discrepancy, not an oracle usefulness score.
            receiver_positions = context[..., 4:10].reshape(*prefix, 3, 2)
            track_future = (
                tracks[..., :2] + tracks[..., 2:4] * self.first_horizon_seconds
            )
            innovation = track_future - receiver_positions
            discrepancy = innovation.square().sum(-1)
            missing = 1 - context[..., 10:13]
            score = discrepancy * missing * tracks[..., 5]
            selected = F.one_hot(score.argmax(-1), 3).to(tracks.dtype)
            residual_track = torch.cat([innovation, tracks[..., 2:]], dim=-1)
            payload = (residual_track * selected.unsqueeze(-1)).sum(-2)
        else:
            payload = sender_states.new_zeros(*prefix, 8)
        return payload, selected

    def forward(
        self,
        receiver_states: Tensor,
        sender_states: Tensor,
        context: Tensor,
        sender_observations: Tensor,
        tracks: Tensor,
        *,
        intervention: str = "normal",
        permutation: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        sender_context = context
        if intervention == "context_shuffle":
            if permutation is None:
                raise ValueError("context shuffle requires a permutation")
            sender_context = context[permutation]
        payload, selected = self.message(
            sender_states, sender_context, sender_observations, tracks
        )
        if intervention == "zero":
            payload, selected = torch.zeros_like(payload), torch.zeros_like(selected)
        elif intervention == "shuffle":
            if permutation is None:
                raise ValueError("message shuffle requires a permutation")
            payload, selected = payload[permutation], selected[permutation]
        elif intervention not in {"normal", "context_shuffle"}:
            raise ValueError(f"unknown intervention: {intervention}")
        return (
            self.fusion(receiver_states, context, payload, selected),
            payload,
            selected,
        )
