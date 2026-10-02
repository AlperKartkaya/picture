"""M3 communication baseline suite.

M3 keeps the simulator and local predictive model deliberately small while
making the comparison more realistic than the M2 oracle.  B1 and B2 derive
messages from the sender's local observation history.  B3 and B4 use a frozen
local GRU state and train only a lightweight receiver fusion head (with B4
learning a fixed-size projection before transmission).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from predictive_comm.data import TrajectoryBatch
from predictive_comm.training import set_seed, train_world_model
from predictive_comm.world_models import LocalPredictiveGRU

from .communication import CommunicationBaselineResult, _result


@dataclass(frozen=True)
class M3CommunicationComparison:
    """Validation metrics and measured payload costs for B0--B4."""

    sender_index: int
    receiver_index: int
    dt: float
    float_bytes: int
    validation_start: int
    train_sender_only_steps: int
    validation_sender_visible_steps: int
    validation_receiver_visible_steps: int
    validation_receiver_blind_steps: int
    validation_sender_only_steps: int
    latent_dim: int
    bottleneck_dim: int
    baselines: tuple[CommunicationBaselineResult, ...]
    training: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly experiment results."""
        b1 = self.baseline("B1 raw observation sharing")
        b4 = self.baseline("B4 fixed learned bottleneck")
        return {
            "sender_index": self.sender_index,
            "receiver_index": self.receiver_index,
            "dt": self.dt,
            "float_bytes": self.float_bytes,
            "validation_start": self.validation_start,
            "visibility": {
                "train_sender_only_steps": self.train_sender_only_steps,
                "validation_sender_visible_steps": self.validation_sender_visible_steps,
                "validation_receiver_visible_steps": (
                    self.validation_receiver_visible_steps
                ),
                "validation_receiver_blind_steps": self.validation_receiver_blind_steps,
                "validation_sender_only_steps": self.validation_sender_only_steps,
            },
            "representation_dimensions": {
                "raw_observation_floats": 7,
                "structured_state_floats": 4,
                "full_world_representation_floats": self.latent_dim,
                "fixed_bottleneck_floats": self.bottleneck_dim,
            },
            "equal_cost": {
                "raw_observation_bytes": b1.message_bytes,
                "fixed_bottleneck_bytes": b4.message_bytes,
                "matches": b1.message_bytes == b4.message_bytes,
            },
            "baselines": [baseline.to_dict() for baseline in self.baselines],
            "training": self.training,
        }

    def baseline(self, name: str) -> CommunicationBaselineResult:
        """Look up one named baseline."""
        for baseline in self.baselines:
            if baseline.name == name:
                return baseline
        raise KeyError(f"unknown communication baseline: {name}")


@dataclass(frozen=True)
class M3Evaluation:
    """Comparison plus checkpoint payloads produced by an M3 run."""

    comparison: M3CommunicationComparison
    checkpoint: dict[str, Any]


class _FusionRegressor(nn.Module):
    """Receiver predictor with an optional sender-latent bottleneck."""

    def __init__(
        self,
        *,
        latent_dim: int,
        receiver_context_dim: int = 9,
        bottleneck_dim: int | None = None,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.message_projection = (
            nn.Identity()
            if bottleneck_dim is None
            else nn.Linear(latent_dim, bottleneck_dim)
        )
        message_dim = latent_dim if bottleneck_dim is None else bottleneck_dim
        self.head = nn.Sequential(
            nn.Linear(receiver_context_dim + message_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, receiver_context: Tensor, sender_latent: Tensor) -> Tensor:
        message = self.message_projection(sender_latent)
        return self.head(torch.cat([receiver_context, message], dim=-1))


def evaluate_m3_baselines(
    trajectories: TrajectoryBatch,
    *,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    float_bytes: int = 4,
    observation_dim: int = 7,
    action_dim: int = 2,
    embedding_dim: int = 32,
    latent_dim: int = 64,
    bottleneck_dim: int = 7,
    world_model_epochs: int = 20,
    world_model_learning_rate: float = 1e-3,
    fusion_epochs: int = 250,
    fusion_learning_rate: float = 3e-3,
    complementary_weight: float = 8.0,
    validation_fraction: float = 0.25,
    seed: int = 0,
    device: str = "cpu",
) -> M3Evaluation:
    """Evaluate sender-local B1/B2 and frozen-GRU B3/B4 baselines.

    B1 sends the seven raw observation floats.  B2 sends a four-float causal
    constant-velocity track estimated from the sender's observations.  B3
    sends the full frozen GRU latent.  B4 learns a fixed-size projection of
    that latent; its default width is seven floats, exactly matching B1's
    payload cost.  Fusion heads are trained with ground-truth target position
    labels, but the labels never enter the transmitted messages.
    """
    _validate_inputs(
        trajectories,
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=dt,
        float_bytes=float_bytes,
        observation_dim=observation_dim,
        action_dim=action_dim,
        world_model_epochs=world_model_epochs,
        world_model_learning_rate=world_model_learning_rate,
        fusion_epochs=fusion_epochs,
        fusion_learning_rate=fusion_learning_rate,
        complementary_weight=complementary_weight,
        bottleneck_dim=bottleneck_dim,
        validation_fraction=validation_fraction,
    )
    set_seed(seed)
    model_config = {
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "embedding_dim": embedding_dim,
        "latent_dim": latent_dim,
    }
    model = LocalPredictiveGRU(**model_config).to(device)
    world_model_result = train_world_model(
        model,
        trajectories,
        epochs=world_model_epochs,
        learning_rate=world_model_learning_rate,
        validation_fraction=validation_fraction,
        device=device,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    observations = torch.from_numpy(trajectories.observations).to(device)
    actions = torch.from_numpy(trajectories.actions).to(device)
    with torch.no_grad():
        output = model(observations, actions)
    sender_latents = output.latent[:, :, sender_index].detach().cpu()

    receiver_context = _receiver_context(trajectories, receiver_index)
    target = _next_target(trajectories, dt)
    sender_only = (
        trajectories.visibility[:, :, sender_index]
        & ~(trajectories.visibility[:, :, receiver_index])
    )
    validation_start = world_model_result.validation_start
    if not sender_only[:validation_start].any():
        raise ValueError("M3 training split has no sender-visible/receiver-blind steps")
    if not sender_only[validation_start:].any():
        raise ValueError(
            "M3 validation split has no sender-visible/receiver-blind steps"
        )
    validation_mask = np.ones(
        (trajectories.num_episodes - validation_start, trajectories.horizon),
        dtype=bool,
    )
    validation_sender_only = sender_only[validation_start:]

    receiver_no_comm = _receiver_no_communication(trajectories, receiver_index)[
        validation_start:
    ]
    sender_track = _sender_local_track(
        trajectories,
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=dt,
    )[validation_start:]
    target_validation = target[validation_start:]
    b0 = _result(
        name="B0 no communication",
        estimate=receiver_no_comm,
        target=target_validation,
        all_mask=validation_mask,
        complementary_mask=validation_sender_only,
        message_bytes=0,
        messages_sent=0,
    )
    b1 = _result(
        name="B1 raw observation sharing",
        estimate=sender_track,
        target=target_validation,
        all_mask=validation_mask,
        complementary_mask=validation_sender_only,
        message_bytes=7 * float_bytes,
        messages_sent=int(validation_mask.sum()),
    )
    b2 = _result(
        name="B2 sender structured state",
        estimate=sender_track,
        target=target_validation,
        all_mask=validation_mask,
        complementary_mask=validation_sender_only,
        message_bytes=4 * float_bytes,
        messages_sent=int(validation_mask.sum()),
    )

    train_mask = torch.from_numpy(sender_only[:validation_start].reshape(-1))
    validation_receiver_context = receiver_context[validation_start:]
    validation_sender_latents = sender_latents[validation_start:]
    train_receiver_context = receiver_context[:validation_start]
    train_sender_latents = sender_latents[:validation_start]
    train_target = torch.from_numpy(target[:validation_start])
    validation_target = torch.from_numpy(target_validation)

    fusion_models: dict[str, dict[str, Any]] = {}
    learned_results: list[CommunicationBaselineResult] = []
    for offset, (name, bottleneck) in enumerate(
        (
            ("B3 full world representation", None),
            ("B4 fixed learned bottleneck", bottleneck_dim),
        )
    ):
        set_seed(seed + offset + 1)
        fusion, train_loss, validation_loss = _fit_fusion(
            train_receiver_context,
            train_sender_latents,
            train_target,
            train_mask,
            validation_receiver_context,
            validation_sender_latents,
            validation_target,
            latent_dim=latent_dim,
            bottleneck_dim=bottleneck,
            epochs=fusion_epochs,
            learning_rate=fusion_learning_rate,
            complementary_weight=complementary_weight,
            device=device,
        )
        with torch.no_grad():
            prediction = (
                fusion(
                    validation_receiver_context.to(device),
                    validation_sender_latents.to(device),
                )
                .cpu()
                .numpy()
            )
        message_dim = latent_dim if bottleneck is None else bottleneck
        learned_results.append(
            _result(
                name=name,
                estimate=prediction,
                target=target_validation,
                all_mask=validation_mask,
                complementary_mask=validation_sender_only,
                message_bytes=message_dim * float_bytes,
                messages_sent=int(validation_mask.sum()),
            )
        )
        fusion_models[name] = {
            "bottleneck_dim": bottleneck,
            "state_dict": fusion.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "parameter_count": sum(
                parameter.numel() for parameter in fusion.parameters()
            ),
        }

    training = {
        "world_model": {
            "config": model_config,
            "epochs": world_model_epochs,
            "learning_rate": world_model_learning_rate,
            "validation_fraction": validation_fraction,
            "train_losses": list(world_model_result.train_losses),
            "validation_losses": list(world_model_result.validation_losses),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "frozen_before_fusion": True,
        },
        "fusion": {
            "epochs": fusion_epochs,
            "learning_rate": fusion_learning_rate,
            "complementary_weight": complementary_weight,
            "heads": {
                name: {
                    "train_loss": values["train_loss"],
                    "validation_loss": values["validation_loss"],
                    "parameter_count": values["parameter_count"],
                }
                for name, values in fusion_models.items()
            },
        },
    }
    comparison = M3CommunicationComparison(
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=float(dt),
        float_bytes=int(float_bytes),
        validation_start=validation_start,
        train_sender_only_steps=int(sender_only[:validation_start].sum()),
        validation_sender_visible_steps=int(
            trajectories.visibility[validation_start:, :, sender_index].sum()
        ),
        validation_receiver_visible_steps=int(
            trajectories.visibility[validation_start:, :, receiver_index].sum()
        ),
        validation_receiver_blind_steps=int(
            (~trajectories.visibility[validation_start:, :, receiver_index]).sum()
        ),
        validation_sender_only_steps=int(validation_sender_only.sum()),
        latent_dim=latent_dim,
        bottleneck_dim=bottleneck_dim,
        baselines=(b0, b1, b2, *learned_results),
        training=training,
    )
    checkpoint = {
        "model_config": model_config,
        "world_model_state_dict": model.state_dict(),
        "fusion_models": fusion_models,
    }
    return M3Evaluation(comparison=comparison, checkpoint=checkpoint)


def _fit_fusion(
    receiver_context: Tensor,
    sender_latents: Tensor,
    target: Tensor,
    complementary_mask: Tensor,
    validation_receiver_context: Tensor,
    validation_sender_latents: Tensor,
    validation_target: Tensor,
    *,
    latent_dim: int,
    bottleneck_dim: int | None,
    epochs: int,
    learning_rate: float,
    complementary_weight: float,
    device: str,
) -> tuple[_FusionRegressor, float, float]:
    """Train one receiver head, emphasizing the sender-only subset."""
    model = _FusionRegressor(
        latent_dim=latent_dim,
        bottleneck_dim=bottleneck_dim,
    ).to(device)
    context = receiver_context.reshape(-1, receiver_context.shape[-1]).to(device)
    latents = sender_latents.reshape(-1, sender_latents.shape[-1]).to(device)
    targets = target.reshape(-1, target.shape[-1]).to(device)
    mask = complementary_mask.to(device)
    weights = torch.ones_like(mask, dtype=torch.float32)
    weights[mask] = complementary_weight
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loss = float("nan")
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(context, latents)
        per_item_loss = torch.mean((prediction - targets) ** 2, dim=-1)
        loss = torch.mean(per_item_loss * weights)
        loss.backward()
        optimizer.step()
        train_loss = float(loss.detach().cpu())
    model.eval()
    with torch.no_grad():
        validation_loss = float(
            torch.mean(
                (
                    model(
                        validation_receiver_context.to(device),
                        validation_sender_latents.to(device),
                    )
                    - validation_target.to(device)
                )
                ** 2
            )
            .detach()
            .cpu()
        )
    return model, train_loss, validation_loss


def _receiver_no_communication(
    trajectories: TrajectoryBatch,
    receiver_index: int,
) -> np.ndarray:
    """Return the causal B0 estimate for every transition."""
    estimates = np.zeros(
        (trajectories.num_episodes, trajectories.horizon, 2), dtype=np.float32
    )
    for episode in range(trajectories.num_episodes):
        last_known: np.ndarray | None = None
        for step in range(trajectories.horizon):
            observation = trajectories.observations[episode, step, receiver_index]
            if trajectories.visibility[episode, step, receiver_index]:
                last_known = observation[:2] + observation[4:6]
            if last_known is not None:
                estimates[episode, step] = last_known
    return estimates


def _sender_local_track(
    trajectories: TrajectoryBatch,
    *,
    sender_index: int,
    receiver_index: int,
    dt: float,
) -> np.ndarray:
    """Estimate target position from sender observations only, with fallback."""
    estimates = np.zeros(
        (trajectories.num_episodes, trajectories.horizon, 2), dtype=np.float32
    )
    for episode in range(trajectories.num_episodes):
        receiver_last: np.ndarray | None = None
        sender_track: np.ndarray | None = None
        sender_velocity = np.zeros(2, dtype=np.float32)
        for step in range(trajectories.horizon):
            receiver_observation = trajectories.observations[
                episode, step, receiver_index
            ]
            if trajectories.visibility[episode, step, receiver_index]:
                receiver_last = receiver_observation[:2] + receiver_observation[4:6]
            sender_observation = trajectories.observations[episode, step, sender_index]
            if trajectories.visibility[episode, step, sender_index]:
                current = sender_observation[:2] + sender_observation[4:6]
                if sender_track is not None:
                    sender_velocity = (current - sender_track) / np.float32(dt)
                sender_track = current.copy()
            elif sender_track is not None:
                sender_track = sender_track + sender_velocity * np.float32(dt)
            estimate = sender_track if sender_track is not None else receiver_last
            if estimate is not None:
                estimates[episode, step] = estimate
    return estimates


def _receiver_context(
    trajectories: TrajectoryBatch,
    receiver_index: int,
) -> Tensor:
    """Build ``[receiver observation, receiver last-known target]`` context."""
    context = np.zeros(
        (trajectories.num_episodes, trajectories.horizon, 9), dtype=np.float32
    )
    for episode in range(trajectories.num_episodes):
        last_known = np.zeros(2, dtype=np.float32)
        for step in range(trajectories.horizon):
            observation = trajectories.observations[episode, step, receiver_index]
            if trajectories.visibility[episode, step, receiver_index]:
                last_known = observation[:2] + observation[4:6]
            context[episode, step, :7] = observation
            context[episode, step, 7:] = last_known
    return torch.from_numpy(context)


def _next_target(trajectories: TrajectoryBatch, dt: float) -> np.ndarray:
    """Compute one-step target position labels from diagnostic dynamics."""
    state = trajectories.ground_truth_state
    return (state[..., :2] + state[..., 2:4] * np.float32(dt)).astype(np.float32)


def _validate_inputs(
    trajectories: TrajectoryBatch,
    *,
    sender_index: int,
    receiver_index: int,
    dt: float,
    float_bytes: int,
    observation_dim: int,
    action_dim: int,
    world_model_epochs: int,
    world_model_learning_rate: float,
    fusion_epochs: int,
    fusion_learning_rate: float,
    complementary_weight: float,
    bottleneck_dim: int,
    validation_fraction: float,
) -> None:
    if trajectories.num_episodes < 4:
        raise ValueError("M3 requires at least four episodes for train/validation data")
    if trajectories.num_agents < 2:
        raise ValueError("M3 comparison requires at least two agents")
    if not 0 <= sender_index < trajectories.num_agents:
        raise ValueError("sender_index is out of range")
    if not 0 <= receiver_index < trajectories.num_agents:
        raise ValueError("receiver_index is out of range")
    if sender_index == receiver_index:
        raise ValueError("sender_index and receiver_index must differ")
    if dt <= 0 or float_bytes <= 0:
        raise ValueError("dt and float_bytes must be positive")
    if trajectories.observations.shape[-1] != observation_dim:
        raise ValueError("observation_dim does not match trajectories")
    if trajectories.actions.shape[-1] != action_dim:
        raise ValueError("action_dim does not match trajectories")
    if world_model_epochs <= 0 or fusion_epochs <= 0:
        raise ValueError("training epochs must be positive")
    if world_model_learning_rate <= 0 or fusion_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    if complementary_weight <= 0:
        raise ValueError("complementary_weight must be positive")
    if bottleneck_dim <= 0:
        raise ValueError("bottleneck_dim must be positive")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
