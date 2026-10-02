"""Repeat M4/M5 across deterministic seeds and write descriptive summaries."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from predictive_comm.evaluation import evaluate_m5_seed_replication
from predictive_comm.visualization import m5_seed_replication_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/communication/m5_seed_replication.yaml"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override the seed list from the config.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text()) or {}
    base_config_path = Path(config["base_config"])
    base_config = yaml.safe_load(base_config_path.read_text()) or {}
    seeds = [int(seed) for seed in (args.seeds or config.get("seeds", []))]
    if len(seeds) < 2:
        raise ValueError("M5 repeated-seed config must contain at least two seeds")
    output_path = args.output or Path(config["output"])
    plot_path = args.plot or Path(config["plot"])

    data_config = base_config.get("data", {})
    environment = base_config.get("environment", {})
    model_config = base_config.get("model", {})
    communication_config = base_config.get("communication", {})
    training_config = base_config.get("training", {})
    source_config = str(base_config_path)
    replication = evaluate_m5_seed_replication(
        seeds,
        source_config=source_config,
        context_refresh_frequency=float(config.get("context_refresh_frequency", 1.0)),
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
        validation_fraction=float(base_config.get("validation_fraction", 0.25)),
        device=args.device,
    )

    payload = replication.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "config": str(args.config),
            "base_config": source_config,
            "git_commit": _git_commit(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "output_path": str(output_path),
            "plot_path": str(plot_path),
            "protocol_parameters": {
                "episodes": int(data_config.get("episodes", 128)),
                "horizon": int(
                    data_config.get("horizon", environment.get("max_cycles", 32))
                ),
                "sensor_range": float(environment.get("sensor_range", 0.6)),
                "validation_fraction": float(
                    base_config.get("validation_fraction", 0.25)
                ),
                "world_model_epochs": int(
                    training_config.get("world_model_epochs", 20)
                ),
                "fusion_epochs": int(training_config.get("fusion_epochs", 250)),
            },
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    m5_seed_replication_figure(replication, plot_path)

    paired = payload["paired_b4_b6"]
    difference = paired["difference"]
    print(
        "M5 repeated-seed replication: "
        f"seeds={payload['seeds']}, output={output_path}, plot={plot_path}"
    )
    print(
        "B6 minus B4 focused MAE: "
        f"mean={difference['mean']:.6f}, sample_std={difference['sample_std']:.6f}, "
        f"B6 lower on {paired['b6_lower_error_count']}/{payload['seed_count']} seeds"
    )
    for baseline in payload["baseline_summaries"]:
        stats = baseline["focused_mae"]
        print(
            f"{baseline['name']}: effective={baseline['effective_bytes_per_step']:.1f} "
            f"bytes/step, focused_mae={stats['mean']:.6f} ± "
            f"{stats['sample_std']:.6f}"
        )


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "uncommitted"


if __name__ == "__main__":
    main()
