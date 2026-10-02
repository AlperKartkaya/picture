"""Evaluate M4 explicit innovation and learned receiver-conditioned messages."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from predictive_comm.data import collect_tracking_trajectories
from predictive_comm.evaluation import evaluate_m4_learned_communication
from predictive_comm.visualization import communication_tradeoff_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/communication/m4_receiver_conditioned.yaml"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/artifacts")
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text()) or {}
    data_config = config.get("data", {})
    environment = config.get("environment", {})
    seed = int(data_config.get("seed", config.get("seed", 0)))
    trajectories = collect_tracking_trajectories(
        episodes=int(data_config.get("episodes", 128)),
        horizon=int(data_config.get("horizon", environment.get("max_cycles", 32))),
        seed=seed,
        environment=environment,
    )
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    communication_config = config.get("communication", {})
    evaluation = evaluate_m4_learned_communication(
        trajectories,
        sender_index=int(communication_config.get("sender_index", 0)),
        receiver_index=int(communication_config.get("receiver_index", 1)),
        dt=float(environment.get("dt", 0.1)),
        float_bytes=int(communication_config.get("float_bytes", 4)),
        observation_dim=int(model_config.get("observation_dim", 7)),
        action_dim=int(model_config.get("action_dim", 2)),
        embedding_dim=int(
            model_config.get("embedding_dim", model_config.get("encoder_dim", 32))
        ),
        latent_dim=int(model_config.get("latent_dim", 64)),
        bottleneck_dim=int(communication_config.get("bottleneck_dim", 7)),
        message_dim=communication_config.get("message_dim"),
        world_model_epochs=int(training_config.get("world_model_epochs", 20)),
        world_model_learning_rate=float(
            training_config.get("world_model_learning_rate", 1e-3)
        ),
        fusion_epochs=int(training_config.get("fusion_epochs", 250)),
        fusion_learning_rate=float(training_config.get("fusion_learning_rate", 3e-3)),
        complementary_weight=float(training_config.get("complementary_weight", 8.0)),
        validation_fraction=float(config.get("validation_fraction", 0.25)),
        seed=seed,
        device=args.device,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "tracking_m4_trajectories.npz"
    metrics_path = output_dir / "m4_metrics.json"
    checkpoint_path = output_dir / "m4_receiver_conditioned.pt"
    plot_path = output_dir / "m4_communication_tradeoff.png"
    trajectories.save(trajectory_path)
    torch.save(evaluation.checkpoint, checkpoint_path)
    payload = evaluation.comparison.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "seed": seed,
            "episodes": trajectories.num_episodes,
            "horizon": trajectories.horizon,
            "sensor_range": float(environment.get("sensor_range", 0.6)),
            "config": str(args.config),
            "git_commit": _git_commit(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "trajectory_path": str(trajectory_path),
            "checkpoint_path": str(checkpoint_path),
            "baseline_caveat": (
                "B5 is a causal explicit innovation computed from sender-local "
                "tracking and receiver-side context. B6 learns the message and "
                "receiver head while the local GRU is frozen. Both use simulator-"
                "side receiver context as optimistic zero-cost side information; "
                "this is not a complete network accounting."
            ),
        }
    )
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    communication_tradeoff_figure(evaluation.comparison, plot_path)
    print(
        f"M4 comparison: validation_sender_only_steps="
        f"{evaluation.comparison.base.validation_sender_only_steps}, "
        f"metrics={metrics_path}, plot={plot_path}, checkpoint={checkpoint_path}"
    )
    for baseline in evaluation.comparison.baselines:
        print(
            f"{baseline.name}: complementary_mae="
            f"{baseline.complementary_position_mae:.6f}, "
            f"bytes_per_step={baseline.bytes_per_evaluated_step:.1f}"
        )
    print("M4 message ablations:", json.dumps(evaluation.comparison.message_analysis))


def _git_commit() -> str:
    """Return the current commit for the experiment registry."""
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "uncommitted"


if __name__ == "__main__":
    main()
