"""Small Matplotlib figures for inspecting M1 predictive behavior."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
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


def tracking_scene_figure(
    observations: NDArray[np.float32],
    ground_truth_state: NDArray[np.float32],
) -> Figure:
    """Render one collected episode as a target/agent trajectory scene."""
    if observations.ndim != 3 or observations.shape[-1] < 2:
        raise ValueError("observations must have shape [time, agents, features]")
    if ground_truth_state.ndim != 2 or ground_truth_state.shape[-1] < 2:
        raise ValueError("ground_truth_state must have shape [time, state]")

    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    axis.plot(
        ground_truth_state[:, 0],
        ground_truth_state[:, 1],
        color="black",
        linewidth=2,
        label="target",
    )
    for agent_index in range(observations.shape[1]):
        axis.plot(
            observations[:, agent_index, 0],
            observations[:, agent_index, 1],
            label=f"agent {agent_index}",
        )
    axis.scatter(
        ground_truth_state[0, 0],
        ground_truth_state[0, 1],
        color="black",
        marker="o",
        zorder=3,
    )
    axis.set_title("Collected tracking episode")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.axis("equal")
    axis.legend(frameon=False)
    return figure
