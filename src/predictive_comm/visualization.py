"""Small Matplotlib figures for inspecting M1 predictive behavior."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


def plot_rollout(
    *,
    initial_observation: NDArray[np.float32],
    actions: NDArray[np.float32],
    actual_next_observations: NDArray[np.float32],
    predicted_next_observations: NDArray[np.float32],
    output_path: str | Path,
    agent_index: int = 0,
) -> Path:
    """Plot one agent's actual and autoregressive local position rollout."""
    if actual_next_observations.shape != predicted_next_observations.shape:
        raise ValueError("actual and predicted rollouts must have identical shapes")
    if actual_next_observations.ndim != 3:
        raise ValueError("rollouts must have shape [time, agents, features]")
    if initial_observation.ndim != 2 or actions.ndim != 3:
        raise ValueError("initial_observation/actions have unexpected ranks")
    if not 0 <= agent_index < actual_next_observations.shape[1]:
        raise ValueError("agent_index is out of range")

    del actions  # Kept in the signature so the figure call mirrors the data flow.
    time = np.arange(actual_next_observations.shape[0])
    actual = actual_next_observations[:, agent_index, :2]
    predicted = predicted_next_observations[:, agent_index, :2]
    start = initial_observation[agent_index, :2]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    axes[0].plot(actual[:, 0], actual[:, 1], label="actual", linewidth=2)
    axes[0].plot(predicted[:, 0], predicted[:, 1], "--", label="predicted")
    axes[0].scatter(*start, marker="o", color="black", label="start", zorder=3)
    axes[0].set_title(f"Agent {agent_index} position")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False)
    axes[0].axis("equal")

    axes[1].plot(time, actual[:, 0], label="actual x", linewidth=2)
    axes[1].plot(time, predicted[:, 0], "--", label="predicted x")
    axes[1].plot(time, actual[:, 1], label="actual y", linewidth=2)
    axes[1].plot(time, predicted[:, 1], "--", label="predicted y")
    axes[1].set_title("Autoregressive rollout")
    axes[1].set_xlabel("prediction step")
    axes[1].set_ylabel("position")
    axes[1].legend(frameon=False, fontsize=8)

    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output
