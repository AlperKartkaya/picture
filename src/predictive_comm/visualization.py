"""Small Matplotlib figures for inspecting M1 predictive behavior."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from predictive_comm.evaluation import CommunicationBaselineResult


class _CommunicationComparisonLike(Protocol):
    """Minimal comparison interface required by the trade-off figure."""

    baselines: tuple[CommunicationBaselineResult, ...]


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


def communication_tradeoff_figure(
    comparison: _CommunicationComparisonLike,
    output_path: str | Path,
) -> Path:
    """Plot prediction quality against measured payload cost for a baseline suite."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    baselines = comparison.baselines
    names = [baseline.name for baseline in baselines]
    labels = (
        [name.split(" ", maxsplit=1)[0] for name in names]
        if len(names) > 2
        else [name.split(" ", maxsplit=1)[1] for name in names]
    )
    costs = [baseline.bytes_per_evaluated_step for baseline in baselines]
    complementary_mae = [baseline.complementary_position_mae for baseline in baselines]
    overall_mae = [baseline.position_mae for baseline in baselines]

    colors = ["#2f6f9f", "#c45a32", "#3f8f6b", "#7a5aa6", "#c28b2c"]
    colors = [colors[index % len(colors)] for index in range(len(labels))]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].scatter(costs, complementary_mae, s=90, color=colors)
    for x_value, y_value, label in zip(costs, complementary_mae, labels, strict=True):
        axes[0].annotate(
            label, (x_value, y_value), xytext=(6, 6), textcoords="offset points"
        )
    axes[0].set_title("Sender-visible / receiver-blind steps")
    axes[0].set_xlabel("Payload bytes per evaluated step")
    axes[0].set_ylabel("Target position MAE")
    axes[0].set_xlim(left=-1)

    axes[1].bar(labels, overall_mae, color=colors)
    axes[1].set_title("All evaluated steps")
    axes[1].set_ylabel("Target position MAE")
    axes[1].tick_params(axis="x", rotation=15)
    if any(name.startswith("B6 ") for name in names):
        title = "M4: receiver-conditioned messages at measured costs"
    elif len(baselines) > 2:
        title = "M3: communication baselines at measured payload costs"
    else:
        title = "M2: communication need before learned messages"
    figure.suptitle(title)
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def m5_seed_replication_figure(
    replication: Mapping[str, Any] | Any,
    output_path: str | Path,
) -> Path:
    """Plot paired B4/B6 seed variation and all-baseline error summaries."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = replication.to_dict() if hasattr(replication, "to_dict") else replication
    paired = payload["paired_b4_b6"]["per_seed"]
    baseline_summaries = payload["baseline_summaries"]

    seeds = [int(row["seed"]) for row in paired]
    b4_values = [float(row["b4_focused_mae"]) for row in paired]
    b6_values = [float(row["b6_focused_mae"]) for row in paired]
    labels = [str(row["name"]).split(" ", maxsplit=1)[0] for row in baseline_summaries]
    costs = [float(row["effective_bytes_per_step"]) for row in baseline_summaries]
    means = [float(row["focused_mae"]["mean"]) for row in baseline_summaries]
    standard_deviations = [
        float(row["focused_mae"]["sample_std"]) for row in baseline_summaries
    ]

    colors = ["#2f6f9f", "#c45a32"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(seeds, b4_values, marker="o", color=colors[0], label="B4")
    axes[0].plot(seeds, b6_values, marker="o", color=colors[1], label="B6")
    axes[0].set_title("Paired focused error by seed")
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Target position MAE")
    axes[0].set_xticks(seeds)
    axes[0].legend(frameon=False)

    axes[1].errorbar(
        costs,
        means,
        yerr=standard_deviations,
        fmt="o",
        capsize=4,
        color="#3f8f6b",
    )
    label_offsets = {
        "B0": (6, 6),
        "B1": (6, 16),
        "B2": (6, -14),
        "B3": (6, 6),
        "B4": (6, 16),
        "B5": (6, -28),
        "B6": (6, 6),
    }
    for x_value, y_value, label in zip(costs, means, labels, strict=True):
        axes[1].annotate(
            label,
            (x_value, y_value),
            xytext=label_offsets.get(label, (6, 6)),
            textcoords="offset points",
        )
    axes[1].set_title("Mean focused error ± sample SD")
    axes[1].set_xlabel("Effective bytes per evaluated step")
    axes[1].set_ylabel("Target position MAE")
    axes[1].set_xlim(left=-1)
    figure.suptitle("M5 repeated-seed replication")
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output
