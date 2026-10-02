"""The explicit observation-embedding and recurrent world-model pipeline."""

from __future__ import annotations

from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ObservationEmbedding(nn.Sequential):
    """Turn one vector observation into a learned embedding.

    The operation is intentionally small and visible::

        embedding = ReLU(observation @ W.T + b)

    The module accepts any tensor whose final dimension is ``observation_dim``.
    For example, ``[batch, time, agents, 7]`` becomes
    ``[batch, time, agents, embedding_dim]``. It keeps the historical
    ``Sequential`` parameter names (``0`` and ``1``) so existing checkpoints
    remain loadable while the project exposes meaningful names through
    :attr:`projection` and :attr:`activation`.
    """

    def __init__(self, observation_dim: int, embedding_dim: int) -> None:
        super().__init__(nn.Linear(observation_dim, embedding_dim), nn.ReLU())
        self.observation_dim = observation_dim
        self.embedding_dim = embedding_dim

    @property
    def projection(self) -> nn.Linear:
        """The learned linear map ``observation_dim -> embedding_dim``."""
        return cast(nn.Linear, self[0])

    @property
    def activation(self) -> nn.ReLU:
        """The element-wise non-linearity applied after the projection."""
        return cast(nn.ReLU, self[1])

    def forward_with_projection(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        """Return both the linear output and the post-ReLU embedding."""
        if observations.ndim < 1 or observations.shape[-1] != self.observation_dim:
            raise ValueError(
                "observations must end with the embedding input dimension "
                f"({self.observation_dim})"
            )
        projected = self.projection(observations)
        return projected, self.activation(projected)

    def forward(self, observations: Tensor) -> Tensor:
        """Return the post-ReLU embedding while preserving leading dimensions."""
        _, embedding = self.forward_with_projection(observations)
        return embedding


class WorldModelOutput(NamedTuple):
    """Every major tensor produced by :class:`LocalPredictiveGRU`.

    All values use the project-owned layout ``[batch, time, agents, features]``:

    - ``predictions``: predicted next observation, usually ``[..., 7]``;
    - ``latent``: recurrent predictive state, usually ``[..., 64]``;
    - ``embedding_pre_activations``: linear projection before ReLU, usually
      ``[..., 32]``;
    - ``observation_embeddings``: post-ReLU observation vectors, usually
      ``[..., 32]``;
    - ``recurrent_inputs``: embedding concatenated with the action, usually
      ``[..., 34]``.
    """

    predictions: Tensor
    latent: Tensor
    embedding_pre_activations: Tensor
    observation_embeddings: Tensor
    recurrent_inputs: Tensor


class LocalPredictiveGRU(nn.Module):
    """Predict each agent's next observation from local history and actions.

    The forward pipeline is explicit: observation projection + ReLU embedding,
    action concatenation, per-agent GRU state update, and next-observation head.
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
        embedding_dim: int = 32,
        latent_dim: int = 64,
        encoder_dim: int | None = None,
    ) -> None:
        super().__init__()
        if encoder_dim is not None:
            # ``encoder_dim`` was the original public keyword. Keep accepting
            # it so first-milestone checkpoints/config snippets still construct
            # the same model after the terminology is clarified.
            if embedding_dim != 32 and embedding_dim != encoder_dim:
                raise ValueError(
                    "embedding_dim and legacy encoder_dim disagree; provide one"
                )
            embedding_dim = encoder_dim
        for name, value in {
            "observation_dim": observation_dim,
            "action_dim": action_dim,
            "embedding_dim": embedding_dim,
            "latent_dim": latent_dim,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim
        # This attribute is retained for old callers that inspected it.
        self.encoder_dim = embedding_dim
        self.latent_dim = latent_dim
        # Keep the storage name ``encoder`` for old state_dict keys. New code
        # should use the semantic ``observation_embedding`` property below.
        self.encoder = ObservationEmbedding(observation_dim, embedding_dim)
        self.gru = nn.GRU(
            input_size=embedding_dim + action_dim,
            hidden_size=latent_dim,
            batch_first=True,
        )
        self.prediction_head = nn.Linear(latent_dim, observation_dim)

    @property
    def observation_embedding(self) -> ObservationEmbedding:
        """The learned observation-to-vector stage."""
        return cast(ObservationEmbedding, self.encoder)

    def project_observations(self, observations: Tensor) -> Tensor:
        """Apply only the learned linear observation projection.

        Input shape: ``[..., observation_dim]``.
        Output shape: ``[..., embedding_dim]`` before ReLU.

        Flattening is only an implementation convenience for applying the same
        linear layer to every batch/time/agent item. It is undone before
        returning, so callers keep their original leading dimensions.
        """
        if observations.ndim < 1 or observations.shape[-1] != self.observation_dim:
            raise ValueError(
                "observations must end with the observation feature dimension "
                f"({self.observation_dim})"
            )
        prefix = observations.shape[:-1]
        flat_observations = observations.reshape(-1, self.observation_dim)
        flat_projections = self.observation_embedding.projection(flat_observations)
        return flat_projections.reshape(*prefix, self.embedding_dim)

    def embed_observations(self, observations: Tensor) -> Tensor:
        """Create post-ReLU embeddings without running the temporal model."""
        projected = self.project_observations(observations)
        return self.observation_embedding.activation(projected)

    def build_recurrent_inputs(
        self, observation_embeddings: Tensor, actions: Tensor
    ) -> Tensor:
        """Append each action to its corresponding observation embedding."""
        if observation_embeddings.ndim != 4 or actions.ndim != 4:
            raise ValueError(
                "observation_embeddings and actions must have shape "
                "[batch, time, agents, features]"
            )
        if observation_embeddings.shape[:3] != actions.shape[:3]:
            raise ValueError(
                "observation_embeddings and actions disagree on batch/time/agent axes"
            )
        if observation_embeddings.shape[-1] != self.embedding_dim:
            raise ValueError("observation_embeddings has the wrong feature dimension")
        if actions.shape[-1] != self.action_dim:
            raise ValueError("actions has the wrong feature dimension")
        return torch.cat([observation_embeddings, actions], dim=-1)

    def update_predictive_state(self, recurrent_inputs: Tensor) -> Tensor:
        """Run the shared GRU independently for each agent stream."""
        if recurrent_inputs.ndim != 4:
            raise ValueError(
                "recurrent_inputs must have shape [batch, time, agents, features]"
            )
        expected_features = self.embedding_dim + self.action_dim
        if recurrent_inputs.shape[-1] != expected_features:
            raise ValueError(
                "recurrent_inputs has the wrong feature dimension "
                f"({expected_features})"
            )
        batch, time, agents, _ = recurrent_inputs.shape
        per_agent_sequence = recurrent_inputs.permute(0, 2, 1, 3).reshape(
            batch * agents, time, expected_features
        )
        recurrent_output, _ = self.gru(per_agent_sequence)
        return recurrent_output.reshape(batch, agents, time, self.latent_dim).permute(
            0, 2, 1, 3
        )

    def predict_next_observations(self, latent: Tensor) -> Tensor:
        """Map each predictive state back to the observation space."""
        if latent.ndim < 1 or latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"latent must end with the latent feature dimension ({self.latent_dim})"
            )
        return self.prediction_head(latent)

    def forward(self, observations: Tensor, actions: Tensor) -> WorldModelOutput:
        """Return teacher-forced next-observation predictions and latent states."""
        self._validate_sequence_inputs(observations, actions)
        embedding_pre_activations = self.project_observations(observations)
        observation_embeddings = self.observation_embedding.activation(
            embedding_pre_activations
        )
        recurrent_inputs = self.build_recurrent_inputs(observation_embeddings, actions)
        latent = self.update_predictive_state(recurrent_inputs)
        predictions = self.predict_next_observations(latent)
        return WorldModelOutput(
            predictions=predictions,
            latent=latent,
            embedding_pre_activations=embedding_pre_activations,
            observation_embeddings=observation_embeddings,
            recurrent_inputs=recurrent_inputs,
        )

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
            embeddings = self.embed_observations(current).reshape(
                batch * agents, self.embedding_dim
            )
            recurrent_input = torch.cat(
                [
                    embeddings,
                    actions[:, cycle].reshape(batch * agents, self.action_dim),
                ],
                dim=-1,
            ).unsqueeze(1)
            recurrent_output, hidden = self.gru(recurrent_input, hidden)
            current = self.predict_next_observations(recurrent_output[:, 0]).reshape(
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
