"""M4 receiver-conditioned communication experiments.

M4 keeps the M3 baselines intact and adds two deliberately narrow comparisons:

* B5 is an explicit innovation/residual message.  It is an interpretable
  reference, but its construction assumes the sender knows the receiver's
  current last-known target estimate.
* B6 is a learned receiver-conditioned message.  A frozen local GRU state and
  the receiver context are mapped to a fixed-size message, then a receiver
  head predicts the next target position.

The receiver context is simulator-side context in this milestone.  It is
therefore side information for an optimistic, controlled experiment rather
than a complete network protocol.  The assumption is recorded in every result
artifact and should be removed or charged for before a deployment claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from predictive_comm.data import TrajectoryBatch
from predictive_comm.training import set_seed

from .communication import CommunicationBaselineResult, _result
from .m3_baselines import (
    M3CommunicationComparison,
    M3Evaluation,
    _next_target,
    _receiver_context,
    _sender_local_track,
    evaluate_m3_baselines,
)

RECEIVER_CONTEXT_DIM = 9
TARGET_DIM = 2


@dataclass(frozen=True)
class M4CommunicationComparison:
    """M3 baselines plus B5/B6 and message-ablation evidence."""

    base: M3CommunicationComparison
    baselines: tuple[CommunicationBaselineResult, ...]
    training: dict[str, Any]
    message_analysis: dict[str, Any]
    receiver_context_assumption: str

    def baseline(self, name: str) -> CommunicationBaselineResult:
        """Look up a named M4 baseline."""
        for baseline in self.baselines:
            if baseline.name == name:
                return baseline
        raise KeyError(f"unknown communication baseline: {name}")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly M4 metrics while preserving M3 fields."""
        values = self.base.to_dict()
        values.update(
            {
                "milestone": "M4",
                "baselines": [baseline.to_dict() for baseline in self.baselines],
                "training": self.training,
                "message_analysis": self.message_analysis,
                "receiver_context_assumption": self.receiver_context_assumption,
                "representation_dimensions": {
                    **values["representation_dimensions"],
                    "innovation_floats": 2,
                    "receiver_conditioned_message_floats": self.training[
                        "receiver_conditioned"
                    ]["message_dim"],
                },
                "equal_cost": {
                    **values["equal_cost"],
                    "receiver_conditioned_message_bytes": self.baseline(
                        "B6 receiver-conditioned learned message"
                    ).message_bytes,
                    "matches_b4": self.baseline(
                        "B4 fixed learned bottleneck"
                    ).message_bytes
                    == self.baseline(
                        "B6 receiver-conditioned learned message"
                    ).message_bytes,
                },
            }
        )
        return values


@dataclass(frozen=True)
class M4Evaluation:
    """M4 comparison and checkpoint payloads."""

    comparison: M4CommunicationComparison
    checkpoint: dict[str, Any]


class ReceiverConditionedMessageModel(nn.Module):
    """Compose a fixed-size message using sender state and receiver context."""

    def __init__(
        self,
        *,
        latent_dim: int,
        message_dim: int = 7,
        receiver_context_dim: int = RECEIVER_CONTEXT_DIM,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or message_dim <= 0 or receiver_context_dim <= 0:
            raise ValueError("model dimensions must be positive")
        self.latent_dim = latent_dim
        self.message_dim = message_dim
        self.receiver_context_dim = receiver_context_dim
        self.hidden_dim = hidden_dim
        self.message_projection = nn.Sequential(
            nn.Linear(latent_dim + receiver_context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, message_dim),
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(receiver_context_dim + message_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, TARGET_DIM),
        )

    def compose_message(
        self, receiver_context: Tensor, sender_latent: Tensor
    ) -> Tensor:
        """Return ``[..., message_dim]`` from receiver context and sender state."""
        self._validate_inputs(receiver_context, sender_latent)
        return self.message_projection(
            torch.cat([receiver_context, sender_latent], dim=-1)
        )

    def predict_from_message(self, receiver_context: Tensor, message: Tensor) -> Tensor:
        """Predict the next target position from context and a message."""
        if receiver_context.shape[:-1] != message.shape[:-1]:
            raise ValueError("receiver_context and message disagree on prefix shape")
        if receiver_context.shape[-1] != self.receiver_context_dim:
            raise ValueError("receiver_context has the wrong feature dimension")
        if message.shape[-1] != self.message_dim:
            raise ValueError("message has the wrong feature dimension")
        return self.prediction_head(torch.cat([receiver_context, message], dim=-1))

    def forward(self, receiver_context: Tensor, sender_latent: Tensor) -> Tensor:
        """Compose a message and immediately predict from it."""
        return self.predict_from_message(
            receiver_context, self.compose_message(receiver_context, sender_latent)
        )

    def _validate_inputs(self, receiver_context: Tensor, sender_latent: Tensor) -> None:
        if receiver_context.shape[:-1] != sender_latent.shape[:-1]:
            raise ValueError(
                "receiver_context and sender_latent disagree on prefix shape"
            )
        if receiver_context.shape[-1] != self.receiver_context_dim:
            raise ValueError("receiver_context has the wrong feature dimension")
        if sender_latent.shape[-1] != self.latent_dim:
            raise ValueError("sender_latent has the wrong feature dimension")


def evaluate_m4_learned_communication(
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
    message_dim: int | None = None,
    world_model_epochs: int = 20,
    world_model_learning_rate: float = 1e-3,
    fusion_epochs: int = 250,
    fusion_learning_rate: float = 3e-3,
    complementary_weight: float = 8.0,
    validation_fraction: float = 0.25,
    seed: int = 0,
    device: str = "cpu",
) -> M4Evaluation:
    """Evaluate M3 plus explicit and learned receiver-conditioned messages.

    B6 defaults to ``message_dim == bottleneck_dim`` so it has the same measured
    float payload as B4.  Its communicator and receiver head are trained while
    the local GRU is frozen, isolating the communication representation.
    """
    if message_dim is None:
        message_dim = bottleneck_dim
    _validate_m4_inputs(
        message_dim=message_dim,
        bottleneck_dim=bottleneck_dim,
        float_bytes=float_bytes,
    )
    base_evaluation: M3Evaluation = evaluate_m3_baselines(
        trajectories,
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=dt,
        float_bytes=float_bytes,
        observation_dim=observation_dim,
        action_dim=action_dim,
        embedding_dim=embedding_dim,
        latent_dim=latent_dim,
        bottleneck_dim=bottleneck_dim,
        world_model_epochs=world_model_epochs,
        world_model_learning_rate=world_model_learning_rate,
        fusion_epochs=fusion_epochs,
        fusion_learning_rate=fusion_learning_rate,
        complementary_weight=complementary_weight,
        validation_fraction=validation_fraction,
        seed=seed,
        device=device,
    )
    set_seed(seed + 10_000)
    model_config = base_evaluation.checkpoint["model_config"]
    local_model = _load_frozen_world_model(
        base_evaluation.checkpoint["world_model_state_dict"],
        model_config,
        device=device,
    )
    observations = torch.from_numpy(trajectories.observations).to(device)
    actions = torch.from_numpy(trajectories.actions).to(device)
    with torch.no_grad():
        sender_latents = (
            local_model(observations, actions).latent[:, :, sender_index].detach().cpu()
        )

    receiver_context = _receiver_context(trajectories, receiver_index)
    target = torch.from_numpy(_next_target(trajectories, dt))
    sender_only = (
        trajectories.visibility[:, :, sender_index]
        & ~trajectories.visibility[:, :, receiver_index]
    )
    validation_start = base_evaluation.comparison.validation_start
    validation_mask = np.ones(
        (trajectories.num_episodes - validation_start, trajectories.horizon),
        dtype=bool,
    )
    validation_sender_only = sender_only[validation_start:]

    # B5 is deliberately explicit: it sends the difference between the sender's
    # causal track and the receiver's current last-known estimate.
    sender_track = _sender_local_track(
        trajectories,
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=dt,
    )
    receiver_last_known = receiver_context[..., 7:].numpy()
    innovation = sender_track - receiver_last_known
    b5_estimate = receiver_last_known + innovation
    b5 = _result(
        name="B5 explicit innovation/residual",
        estimate=b5_estimate[validation_start:],
        target=target[validation_start:].numpy(),
        all_mask=validation_mask,
        complementary_mask=validation_sender_only,
        message_bytes=2 * float_bytes,
        messages_sent=int(validation_mask.sum()),
    )

    train_context = receiver_context[:validation_start]
    train_latents = sender_latents[:validation_start]
    train_target = target[:validation_start]
    validation_context = receiver_context[validation_start:]
    validation_latents = sender_latents[validation_start:]
    validation_target = target[validation_start:]
    train_mask = torch.from_numpy(sender_only[:validation_start].reshape(-1))
    message_model, train_loss, validation_loss = _fit_receiver_conditioned(
        train_context,
        train_latents,
        train_target,
        train_mask,
        validation_context,
        validation_latents,
        validation_target,
        latent_dim=latent_dim,
        message_dim=message_dim,
        epochs=fusion_epochs,
        learning_rate=fusion_learning_rate,
        complementary_weight=complementary_weight,
        device=device,
    )
    message_model.eval()
    with torch.no_grad():
        context_device = validation_context.to(device)
        latent_device = validation_latents.to(device)
        normal_messages = message_model.compose_message(context_device, latent_device)
        normal_prediction = message_model.predict_from_message(
            context_device, normal_messages
        )
        zero_prediction = message_model.predict_from_message(
            context_device, torch.zeros_like(normal_messages)
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + 100)
        permutation = torch.randperm(
            normal_messages.shape[0] * normal_messages.shape[1],
            generator=generator,
            device=device,
        )
        shuffled_messages = normal_messages.reshape(-1, message_dim)[
            permutation
        ].reshape(normal_messages.shape)
        shuffled_prediction = message_model.predict_from_message(
            context_device, shuffled_messages
        )
    target_validation = validation_target.numpy()
    b6 = _result(
        name="B6 receiver-conditioned learned message",
        estimate=normal_prediction.cpu().numpy(),
        target=target_validation,
        all_mask=validation_mask,
        complementary_mask=validation_sender_only,
        message_bytes=message_dim * float_bytes,
        messages_sent=int(validation_mask.sum()),
    )
    analysis = {
        "normal_message": _prediction_summary(
            normal_prediction.cpu().numpy(), target_validation, validation_sender_only
        ),
        "zero_message": _prediction_summary(
            zero_prediction.cpu().numpy(), target_validation, validation_sender_only
        ),
        "shuffled_message": _prediction_summary(
            shuffled_prediction.cpu().numpy(), target_validation, validation_sender_only
        ),
        "message_mean_abs": normal_messages.abs().mean(dim=(0, 1)).cpu().tolist(),
        "message_std": normal_messages.std(dim=(0, 1)).cpu().tolist(),
        "shuffle_seed": seed + 100,
    }
    training = {
        **base_evaluation.comparison.training,
        "receiver_conditioned": {
            "message_dim": message_dim,
            "epochs": fusion_epochs,
            "learning_rate": fusion_learning_rate,
            "complementary_weight": complementary_weight,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "parameter_count": sum(
                parameter.numel() for parameter in message_model.parameters()
            ),
            "world_model_frozen": True,
            "model": {
                "latent_dim": latent_dim,
                "receiver_context_dim": RECEIVER_CONTEXT_DIM,
                "message_dim": message_dim,
                "hidden_dim": message_model.hidden_dim,
            },
        },
    }
    comparison = M4CommunicationComparison(
        base=base_evaluation.comparison,
        baselines=(*base_evaluation.comparison.baselines, b5, b6),
        training=training,
        message_analysis=analysis,
        receiver_context_assumption=(
            "B5/B6 use the receiver's simulator-side last-known target estimate as "
            "sender context at zero upstream communication cost. This isolates the "
            "receiver-conditioned message question; it is optimistic and is not a "
            "complete network accounting."
        ),
    )
    checkpoint = {
        **base_evaluation.checkpoint,
        "receiver_conditioned": {
            "model_config": {
                "latent_dim": latent_dim,
                "message_dim": message_dim,
                "receiver_context_dim": RECEIVER_CONTEXT_DIM,
                "hidden_dim": message_model.hidden_dim,
            },
            "state_dict": {
                key: value.detach().cpu()
                for key, value in message_model.state_dict().items()
            },
        },
    }
    return M4Evaluation(comparison=comparison, checkpoint=checkpoint)


def _fit_receiver_conditioned(
    receiver_context: Tensor,
    sender_latents: Tensor,
    target: Tensor,
    complementary_mask: Tensor,
    validation_receiver_context: Tensor,
    validation_sender_latents: Tensor,
    validation_target: Tensor,
    *,
    latent_dim: int,
    message_dim: int,
    epochs: int,
    learning_rate: float,
    complementary_weight: float,
    device: str,
) -> tuple[ReceiverConditionedMessageModel, float, float]:
    """Train communicator and receiver head with a weighted prediction loss."""
    model = ReceiverConditionedMessageModel(
        latent_dim=latent_dim,
        message_dim=message_dim,
    ).to(device)
    context = receiver_context.reshape(-1, RECEIVER_CONTEXT_DIM).to(device)
    latents = sender_latents.reshape(-1, latent_dim).to(device)
    targets = target.reshape(-1, TARGET_DIM).to(device)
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


def _prediction_summary(
    prediction: np.ndarray,
    target: np.ndarray,
    complementary_mask: np.ndarray,
) -> dict[str, Any]:
    """Summarize an ablation without pretending it is a separate baseline."""
    errors = prediction - target
    complementary_errors = errors[complementary_mask]
    return {
        "position_mae": float(np.mean(np.abs(errors))),
        "position_mse": float(np.mean(np.square(errors))),
        "complementary_position_mae": float(np.mean(np.abs(complementary_errors))),
        "complementary_position_mse": float(np.mean(np.square(complementary_errors))),
        "complementary_steps": int(complementary_mask.sum()),
    }


def _load_frozen_world_model(
    state_dict: dict[str, Tensor], model_config: dict[str, Any], device: str
) -> nn.Module:
    """Restore M3's local predictor and freeze it for M4."""
    from predictive_comm.world_models import LocalPredictiveGRU

    model = LocalPredictiveGRU(**model_config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _validate_m4_inputs(
    *, message_dim: int, bottleneck_dim: int, float_bytes: int
) -> None:
    if message_dim <= 0 or bottleneck_dim <= 0:
        raise ValueError("message_dim and bottleneck_dim must be positive")
    if float_bytes <= 0:
        raise ValueError("float_bytes must be positive")
