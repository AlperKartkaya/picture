"""Application services shared by the local workbench and future frontends."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from predictive_comm.data import TrajectoryBatch, collect_tracking_trajectories
from predictive_comm.evaluation import (
    CommunicationComparison,
    M3CommunicationComparison,
    M3Evaluation,
    M4CommunicationComparison,
    M4Evaluation,
    M5CostAudit,
    M5SeedReplication,
    audit_receiver_context_cost,
    evaluate_m3_baselines,
    evaluate_m4_learned_communication,
    evaluate_m5_seed_replication,
    evaluate_structured_communication,
)
from predictive_comm.training import TrainingResult, set_seed, train_world_model
from predictive_comm.world_models import LocalPredictiveGRU


@dataclass(frozen=True)
class WorkbenchPaths:
    """Repository-relative locations surfaced by the developer workbench."""

    root: Path

    @property
    def artifact_dir(self) -> Path:
        return self.root / "experiments" / "artifacts"

    @property
    def trajectory_path(self) -> Path:
        return self.artifact_dir / "tracking_trajectories.npz"

    @property
    def metrics_path(self) -> Path:
        return self.artifact_dir / "m1_metrics.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.artifact_dir / "gru_world_model.pt"

    @property
    def rollout_plot_path(self) -> Path:
        return self.artifact_dir / "gru_rollout.png"

    @property
    def m2_trajectory_path(self) -> Path:
        return self.artifact_dir / "tracking_m2_trajectories.npz"

    @property
    def m2_metrics_path(self) -> Path:
        return self.artifact_dir / "m2_metrics.json"

    @property
    def m2_plot_path(self) -> Path:
        return self.artifact_dir / "m2_communication_tradeoff.png"

    @property
    def m3_trajectory_path(self) -> Path:
        return self.artifact_dir / "tracking_m3_trajectories.npz"

    @property
    def m3_metrics_path(self) -> Path:
        return self.artifact_dir / "m3_metrics.json"

    @property
    def m3_checkpoint_path(self) -> Path:
        return self.artifact_dir / "m3_baselines.pt"

    @property
    def m3_plot_path(self) -> Path:
        return self.artifact_dir / "m3_communication_tradeoff.png"

    @property
    def m4_trajectory_path(self) -> Path:
        return self.artifact_dir / "tracking_m4_trajectories.npz"

    @property
    def m4_metrics_path(self) -> Path:
        return self.artifact_dir / "m4_metrics.json"

    @property
    def m4_checkpoint_path(self) -> Path:
        return self.artifact_dir / "m4_receiver_conditioned.pt"

    @property
    def m4_plot_path(self) -> Path:
        return self.artifact_dir / "m4_communication_tradeoff.png"

    @property
    def m5_cost_metrics_path(self) -> Path:
        return self.artifact_dir / "m5_cost_audit.json"

    @property
    def m5_seed_replication_metrics_path(self) -> Path:
        return self.artifact_dir / "m5_seed_replication.json"

    @property
    def m5_seed_replication_plot_path(self) -> Path:
        return self.artifact_dir / "m5_seed_replication.png"

    @property
    def docs_html_path(self) -> Path:
        return self.root / "docs" / "book" / "_book" / "index.html"

    @property
    def docs_pdf_path(self) -> Path:
        return (
            self.root
            / "docs"
            / "book"
            / "_book"
            / "Predictive-Communication-Between-Distributed-World-Models.pdf"
        )


@dataclass(frozen=True)
class TrainingSummary:
    """Serializable summary of one workbench training action."""

    result: TrainingResult
    metrics_path: Path
    checkpoint_path: Path
    rollout_plot_path: Path
    rollout_episode: int
    position_mae_first: float
    position_mae_last: float


@dataclass(frozen=True)
class M2RunSummary:
    """Artifacts produced by one M2 structured-baseline comparison."""

    comparison: CommunicationComparison
    trajectory_path: Path
    metrics_path: Path
    plot_path: Path


@dataclass(frozen=True)
class M3RunSummary:
    """Artifacts produced by the M3 baseline suite."""

    comparison: M3CommunicationComparison
    trajectory_path: Path
    metrics_path: Path
    checkpoint_path: Path
    plot_path: Path


@dataclass(frozen=True)
class M4RunSummary:
    """Artifacts produced by the M4 receiver-conditioned comparison."""

    comparison: M4CommunicationComparison
    trajectory_path: Path
    metrics_path: Path
    checkpoint_path: Path
    plot_path: Path


@dataclass(frozen=True)
class DocumentationBuild:
    """Captured output from a fresh Quarto build."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0


@dataclass(frozen=True)
class CommandResult:
    """Captured result for a fixed, reproducible project command."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0


@dataclass(frozen=True)
class TrackingStepTrace:
    """One recorded transition that demonstrates why communication can help.

    The structured message is the M2 oracle upper bound: current target position
    and velocity from diagnostic simulator state. It is intentionally not a
    deployable sensor message or a learned representation.
    """

    episode: int
    step: int
    sender_visible: bool
    receiver_visible: bool
    sender_observation: np.ndarray
    receiver_observation: np.ndarray
    current_target: np.ndarray
    next_target: np.ndarray
    no_communication_prediction: np.ndarray
    structured_message: np.ndarray
    with_communication_prediction: np.ndarray
    no_communication_mae: float
    with_communication_mae: float


def build_tracking_step_trace(
    *,
    observations: np.ndarray,
    ground_truth_state: np.ndarray,
    visibility: np.ndarray,
    dt: float,
    sender_index: int = 0,
    receiver_index: int = 1,
) -> TrackingStepTrace:
    """Extract the first sender-visible/receiver-blind transition.

    B0 carries forward the receiver's last locally observed target position.
    B2 sends ``[target_x, target_y, velocity_x, velocity_y]`` and therefore
    predicts the next position exactly in this deterministic fixture.
    """
    if observations.ndim != 4 or observations.shape[-1] != 7:
        raise ValueError("observations must have shape [episode, time, agent, 7]")
    if ground_truth_state.shape[:2] != observations.shape[:2]:
        raise ValueError("ground_truth_state must match episode and time axes")
    if visibility.shape != observations.shape[:3]:
        raise ValueError("visibility must match episode, time, and agent axes")
    if dt <= 0:
        raise ValueError("dt must be positive")

    for episode in range(observations.shape[0]):
        last_known: np.ndarray | None = None
        for step in range(observations.shape[1]):
            receiver_observation = observations[episode, step, receiver_index]
            if visibility[episode, step, receiver_index]:
                last_known = receiver_observation[:2] + receiver_observation[4:6]
            if not (
                visibility[episode, step, sender_index]
                and not visibility[episode, step, receiver_index]
            ):
                continue

            state = ground_truth_state[episode, step]
            current_target = state[:2].copy()
            velocity = state[2:4].copy()
            next_target = current_target + velocity * np.float32(dt)
            no_communication = (
                np.zeros(2, dtype=np.float32)
                if last_known is None
                else last_known.astype(np.float32, copy=True)
            )
            message = np.concatenate((current_target, velocity)).astype(np.float32)
            return TrackingStepTrace(
                episode=episode,
                step=step,
                sender_visible=True,
                receiver_visible=False,
                sender_observation=observations[episode, step, sender_index].copy(),
                receiver_observation=receiver_observation.copy(),
                current_target=current_target,
                next_target=next_target,
                no_communication_prediction=no_communication,
                structured_message=message,
                with_communication_prediction=next_target.copy(),
                no_communication_mae=float(
                    np.mean(np.abs(no_communication - next_target))
                ),
                with_communication_mae=0.0,
            )
    raise ValueError("no sender-visible/receiver-blind transition exists")


def generate_trajectories(
    paths: WorkbenchPaths,
    *,
    episodes: int,
    horizon: int,
    seed: int,
    environment: dict[str, Any] | None = None,
) -> TrajectoryBatch:
    """Generate and persist trajectories through the project-owned API."""
    trajectories = collect_tracking_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed,
        environment=environment,
    )
    paths.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    trajectories.save(paths.trajectory_path)
    return trajectories


def train_m1(
    paths: WorkbenchPaths,
    trajectories: TrajectoryBatch,
    *,
    seed: int,
    observation_dim: int,
    action_dim: int,
    embedding_dim: int,
    latent_dim: int,
    epochs: int,
    learning_rate: float,
    validation_fraction: float,
    device: str = "cpu",
) -> TrainingSummary:
    """Train M1 and persist metrics, checkpoint, and held-out rollout figure."""
    from predictive_comm.visualization import plot_rollout

    set_seed(seed)
    model_config = {
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "embedding_dim": embedding_dim,
        "latent_dim": latent_dim,
    }
    model = LocalPredictiveGRU(**model_config)
    result = train_world_model(
        model,
        trajectories,
        epochs=epochs,
        learning_rate=learning_rate,
        validation_fraction=validation_fraction,
        device=device,
    )

    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model_config,
            "state_dict": model.state_dict(),
            "train_losses": result.train_losses,
            "validation_losses": result.validation_losses,
        },
        paths.checkpoint_path,
    )
    rollout_episode = result.validation_start
    model.eval()
    initial_observations = torch.from_numpy(
        trajectories.observations[rollout_episode : rollout_episode + 1, 0]
    ).to(device)
    actions = torch.from_numpy(
        trajectories.actions[rollout_episode : rollout_episode + 1]
    ).to(device)
    with torch.no_grad():
        predicted = (
            model.predict_rollout(initial_observations, actions)[0].cpu().numpy()
        )
    actual = trajectories.next_observations[rollout_episode]
    position_mae = np.mean(
        np.abs(predicted[:, 0, :2] - actual[:, 0, :2]),
        axis=1,
    )
    plot_rollout(
        initial_observation=trajectories.observations[rollout_episode, 0],
        actions=trajectories.actions[rollout_episode],
        actual_next_observations=actual,
        predicted_next_observations=predicted,
        output_path=paths.rollout_plot_path,
    )

    metrics: dict[str, Any] = {
        "run_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(paths.root),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "seed": seed,
        "episodes": trajectories.num_episodes,
        "horizon": trajectories.horizon,
        "model": model_config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "validation_fraction": validation_fraction,
        "validation_start": result.validation_start,
        "train_losses": list(result.train_losses),
        "validation_losses": list(result.validation_losses),
        "rollout_episode": rollout_episode,
        "position_mae_first": float(position_mae[0]),
        "position_mae_last": float(position_mae[-1]),
        "communication": "none",
    }
    paths.metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return TrainingSummary(
        result=result,
        metrics_path=paths.metrics_path,
        checkpoint_path=paths.checkpoint_path,
        rollout_plot_path=paths.rollout_plot_path,
        rollout_episode=rollout_episode,
        position_mae_first=float(position_mae[0]),
        position_mae_last=float(position_mae[-1]),
    )


def load_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest metrics artifact, if one exists."""
    if not paths.metrics_path.exists():
        return None
    return json.loads(paths.metrics_path.read_text())


def load_m2_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest M2 comparison artifact, if one exists."""
    if not paths.m2_metrics_path.exists():
        return None
    return json.loads(paths.m2_metrics_path.read_text())


def load_m3_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest M3 baseline-suite artifact, if one exists."""
    if not paths.m3_metrics_path.exists():
        return None
    return json.loads(paths.m3_metrics_path.read_text())


def load_m4_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest M4 learned-communication artifact, if one exists."""
    if not paths.m4_metrics_path.exists():
        return None
    return json.loads(paths.m4_metrics_path.read_text())


def load_m5_cost_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest M5 receiver-context cost audit, if one exists."""
    if not paths.m5_cost_metrics_path.exists():
        return None
    return json.loads(paths.m5_cost_metrics_path.read_text())


def load_m5_seed_replication_metrics(paths: WorkbenchPaths) -> dict[str, Any] | None:
    """Load the latest repeated-seed replication artifact, if one exists."""
    if not paths.m5_seed_replication_metrics_path.exists():
        return None
    return json.loads(paths.m5_seed_replication_metrics_path.read_text())


def run_m2_structured_comparison(
    paths: WorkbenchPaths,
    *,
    episodes: int,
    horizon: int,
    seed: int,
    sensor_range: float,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    world_limit: float = 2.0,
    float_bytes: int = 4,
    config_path: str = "configs/communication/m2_structured.yaml",
) -> M2RunSummary:
    """Collect a narrow-range dataset and persist the M2 comparison artifacts."""
    from predictive_comm.visualization import communication_tradeoff_figure

    trajectories = collect_tracking_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed,
        environment={
            "sensor_range": sensor_range,
            "dt": dt,
            "world_limit": world_limit,
        },
    )
    comparison = evaluate_structured_communication(
        trajectories,
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=dt,
        float_bytes=float_bytes,
    )
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    trajectories.save(paths.m2_trajectory_path)
    metrics = comparison.to_dict()
    metrics.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(paths.root),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "seed": seed,
            "episodes": trajectories.num_episodes,
            "horizon": trajectories.horizon,
            "sensor_range": sensor_range,
            "config": config_path,
            "trajectory_path": str(paths.m2_trajectory_path),
            "baseline_caveat": (
                "B2 reads diagnostic ground truth and is an ideal structured-state "
                "upper bound, not a deployable sensor or learned communicator."
            ),
        }
    )
    paths.m2_metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    communication_tradeoff_figure(comparison, paths.m2_plot_path)
    return M2RunSummary(
        comparison=comparison,
        trajectory_path=paths.m2_trajectory_path,
        metrics_path=paths.m2_metrics_path,
        plot_path=paths.m2_plot_path,
    )


def run_m3_baseline_suite(
    paths: WorkbenchPaths,
    *,
    episodes: int,
    horizon: int,
    seed: int,
    sensor_range: float,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    world_limit: float = 2.0,
    float_bytes: int = 4,
    bottleneck_dim: int = 7,
    observation_dim: int = 7,
    action_dim: int = 2,
    embedding_dim: int = 32,
    latent_dim: int = 64,
    world_model_epochs: int = 20,
    world_model_learning_rate: float = 1e-3,
    fusion_epochs: int = 250,
    fusion_learning_rate: float = 3e-3,
    complementary_weight: float = 8.0,
    validation_fraction: float = 0.25,
    device: str = "cpu",
    config_path: str = "configs/communication/m3_baselines.yaml",
) -> M3RunSummary:
    """Collect data and persist the M3 baseline suite artifacts."""
    from predictive_comm.visualization import communication_tradeoff_figure

    trajectories = collect_tracking_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed,
        environment={
            "sensor_range": sensor_range,
            "dt": dt,
            "world_limit": world_limit,
        },
    )
    evaluation: M3Evaluation = evaluate_m3_baselines(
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
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    trajectories.save(paths.m3_trajectory_path)
    torch.save(evaluation.checkpoint, paths.m3_checkpoint_path)
    metrics = evaluation.comparison.to_dict()
    metrics.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(paths.root),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "seed": seed,
            "episodes": trajectories.num_episodes,
            "horizon": trajectories.horizon,
            "sensor_range": sensor_range,
            "config": config_path,
            "trajectory_path": str(paths.m3_trajectory_path),
            "checkpoint_path": str(paths.m3_checkpoint_path),
            "baseline_caveat": (
                "B1 and B2 use causal sender-local observation histories. B3 and B4 "
                "freeze the local GRU after M1-style prediction training and train "
                "only receiver fusion heads. Ground-truth labels are used for the "
                "supervised training target, never as transmitted message inputs."
            ),
        }
    )
    paths.m3_metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    communication_tradeoff_figure(evaluation.comparison, paths.m3_plot_path)
    return M3RunSummary(
        comparison=evaluation.comparison,
        trajectory_path=paths.m3_trajectory_path,
        metrics_path=paths.m3_metrics_path,
        checkpoint_path=paths.m3_checkpoint_path,
        plot_path=paths.m3_plot_path,
    )


def run_m4_learned_communication(
    paths: WorkbenchPaths,
    *,
    episodes: int,
    horizon: int,
    seed: int,
    sensor_range: float,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    world_limit: float = 2.0,
    float_bytes: int = 4,
    bottleneck_dim: int = 7,
    message_dim: int | None = None,
    observation_dim: int = 7,
    action_dim: int = 2,
    embedding_dim: int = 32,
    latent_dim: int = 64,
    world_model_epochs: int = 20,
    world_model_learning_rate: float = 1e-3,
    fusion_epochs: int = 250,
    fusion_learning_rate: float = 3e-3,
    complementary_weight: float = 8.0,
    validation_fraction: float = 0.25,
    device: str = "cpu",
    config_path: str = "configs/communication/m4_receiver_conditioned.yaml",
) -> M4RunSummary:
    """Collect data and persist the M4 baseline/ablation artifacts."""
    from predictive_comm.visualization import communication_tradeoff_figure

    trajectories = collect_tracking_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed,
        environment={
            "sensor_range": sensor_range,
            "dt": dt,
            "world_limit": world_limit,
        },
    )
    evaluation: M4Evaluation = evaluate_m4_learned_communication(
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
        message_dim=message_dim,
        world_model_epochs=world_model_epochs,
        world_model_learning_rate=world_model_learning_rate,
        fusion_epochs=fusion_epochs,
        fusion_learning_rate=fusion_learning_rate,
        complementary_weight=complementary_weight,
        validation_fraction=validation_fraction,
        seed=seed,
        device=device,
    )
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    trajectories.save(paths.m4_trajectory_path)
    torch.save(evaluation.checkpoint, paths.m4_checkpoint_path)
    metrics = evaluation.comparison.to_dict()
    metrics.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(paths.root),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "seed": seed,
            "episodes": trajectories.num_episodes,
            "horizon": trajectories.horizon,
            "sensor_range": sensor_range,
            "config": config_path,
            "trajectory_path": str(paths.m4_trajectory_path),
            "checkpoint_path": str(paths.m4_checkpoint_path),
            "baseline_caveat": (
                "B5 is a causal explicit innovation computed from sender-local "
                "tracking and receiver-side context. B6 learns the message and "
                "receiver head while the local GRU is frozen. Both use simulator-"
                "side receiver context as optimistic zero-cost side information; "
                "this is not a complete network accounting."
            ),
        }
    )
    paths.m4_metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    communication_tradeoff_figure(evaluation.comparison, paths.m4_plot_path)
    return M4RunSummary(
        comparison=evaluation.comparison,
        trajectory_path=paths.m4_trajectory_path,
        metrics_path=paths.m4_metrics_path,
        checkpoint_path=paths.m4_checkpoint_path,
        plot_path=paths.m4_plot_path,
    )


def run_m5_cost_audit(
    paths: WorkbenchPaths,
    *,
    context_refresh_frequency: float = 1.0,
    config_path: str = "configs/communication/m5_cost_audit.yaml",
) -> M5CostAudit:
    """Audit M4 traffic with an explicit receiver-context charge."""
    if not paths.m4_metrics_path.exists():
        raise FileNotFoundError(
            f"M5 requires the M4 metrics artifact at `{paths.m4_metrics_path}`. "
            "Run M4 before starting the audit."
        )
    metrics = json.loads(paths.m4_metrics_path.read_text())
    audit = audit_receiver_context_cost(
        metrics,
        source_metrics_path=str(paths.m4_metrics_path),
        context_refresh_frequency=context_refresh_frequency,
    )
    payload = audit.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "config": config_path,
            "output_path": str(paths.m5_cost_metrics_path),
        }
    )
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    paths.m5_cost_metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    return audit


def run_m5_seed_replication(
    paths: WorkbenchPaths,
    *,
    seeds: Sequence[int],
    m4_config: dict[str, Any],
    context_refresh_frequency: float = 1.0,
    config_path: str = "configs/communication/m5_seed_replication.yaml",
    source_config: str = "configs/communication/m4_receiver_conditioned.yaml",
    device: str = "cpu",
) -> M5SeedReplication:
    """Repeat the configured M4 protocol and persist descriptive summaries."""
    from predictive_comm.visualization import m5_seed_replication_figure

    data_config = m4_config.get("data", {})
    environment = m4_config.get("environment", {})
    model_config = m4_config.get("model", {})
    communication_config = m4_config.get("communication", {})
    training_config = m4_config.get("training", {})
    replication = evaluate_m5_seed_replication(
        seeds,
        source_config=source_config,
        context_refresh_frequency=context_refresh_frequency,
        episodes=int(data_config.get("episodes", 128)),
        horizon=int(data_config.get("horizon", environment.get("max_cycles", 32))),
        sensor_range=float(environment.get("sensor_range", 0.6)),
        sender_index=int(communication_config.get("sender_index", 0)),
        receiver_index=int(communication_config.get("receiver_index", 1)),
        dt=float(environment.get("dt", 0.1)),
        world_limit=float(environment.get("world_limit", 2.0)),
        float_bytes=int(communication_config.get("float_bytes", 4)),
        bottleneck_dim=int(communication_config.get("bottleneck_dim", 7)),
        message_dim=communication_config.get("message_dim"),
        observation_dim=int(model_config.get("observation_dim", 7)),
        action_dim=int(model_config.get("action_dim", 2)),
        embedding_dim=int(
            model_config.get("embedding_dim", model_config.get("encoder_dim", 32))
        ),
        latent_dim=int(model_config.get("latent_dim", 64)),
        world_model_epochs=int(training_config.get("world_model_epochs", 20)),
        world_model_learning_rate=float(
            training_config.get("world_model_learning_rate", 1e-3)
        ),
        fusion_epochs=int(training_config.get("fusion_epochs", 250)),
        fusion_learning_rate=float(training_config.get("fusion_learning_rate", 3e-3)),
        complementary_weight=float(training_config.get("complementary_weight", 8.0)),
        validation_fraction=float(m4_config.get("validation_fraction", 0.25)),
        device=device,
    )
    payload = replication.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "config": config_path,
            "git_commit": _git_commit(paths.root),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "output_path": str(paths.m5_seed_replication_metrics_path),
            "plot_path": str(paths.m5_seed_replication_plot_path),
        }
    )
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    paths.m5_seed_replication_metrics_path.write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    m5_seed_replication_figure(replication, paths.m5_seed_replication_plot_path)
    return replication


def run_simulator_smoke(paths: WorkbenchPaths, *, timeout: int = 60) -> CommandResult:
    """Run the same fixed simulator smoke command used by CI."""
    command = (sys.executable, "scripts/smoke_test.py")
    completed = subprocess.run(
        command,
        cwd=paths.root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return CommandResult(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def build_documentation(
    paths: WorkbenchPaths, *, timeout: int = 300
) -> DocumentationBuild:
    """Freshly render the tracked HTML and PDF book outputs."""
    quarto = shutil.which("quarto")
    command = (
        [quarto, "render", "docs/book"]
        if quarto
        else ["uvx", "--from", "quarto-cli==1.10.18", "quarto", "render", "docs/book"]
    )
    completed = subprocess.run(
        command,
        cwd=paths.root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return DocumentationBuild(
        command=tuple(command),
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _git_commit(root: Path) -> str:
    """Return the current commit without treating an unborn branch as an error."""
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "uncommitted"
