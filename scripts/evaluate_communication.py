"""Evaluate the M2 no-communication and ideal structured-state baselines."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

from predictive_comm.data import collect_tracking_trajectories
from predictive_comm.evaluation import evaluate_structured_communication
from predictive_comm.visualization import communication_tradeoff_figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/communication/m2_structured.yaml"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/artifacts")
    )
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
    communication_config = config.get("communication", {})
    comparison = evaluate_structured_communication(
        trajectories,
        sender_index=int(communication_config.get("sender_index", 0)),
        receiver_index=int(communication_config.get("receiver_index", 1)),
        dt=float(environment.get("dt", 0.1)),
        float_bytes=int(communication_config.get("float_bytes", 4)),
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "tracking_m2_trajectories.npz"
    metrics_path = output_dir / "m2_metrics.json"
    plot_path = output_dir / "m2_communication_tradeoff.png"
    trajectories.save(trajectory_path)
    payload = comparison.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "seed": seed,
            "episodes": trajectories.num_episodes,
            "horizon": trajectories.horizon,
            "sensor_range": float(environment.get("sensor_range", 1.25)),
            "config": str(args.config),
            "git_commit": _git_commit(),
            "platform": platform.platform(),
            "trajectory_path": str(trajectory_path),
            "baseline_caveat": (
                "B2 reads diagnostic ground truth and is an ideal structured-state "
                "upper bound, not a deployable sensor or learned communicator."
            ),
        }
    )
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    communication_tradeoff_figure(comparison, plot_path)
    print(
        f"M2 comparison: sender_only_steps={comparison.sender_only_steps}, "
        f"metrics={metrics_path}, plot={plot_path}"
    )
    for baseline in comparison.baselines:
        print(
            f"{baseline.name}: complementary_mae="
            f"{baseline.complementary_position_mae:.6f}, "
            f"bytes_per_step={baseline.bytes_per_evaluated_step:.1f}"
        )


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
