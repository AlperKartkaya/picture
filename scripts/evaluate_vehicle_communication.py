"""Reproduce the vehicle world-model/communication study from one YAML config."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from predictive_comm.evaluation.vehicles import run_vehicle_seed, summarize_replicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/communication/vehicle_predictive.yaml"),
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output_dir = Path(config["output_dir"])
    seeds = config["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not isinstance(seed, int) or seed < 0 for seed in seeds)
    ):
        raise ValueError("seeds must be distinct nonnegative integers")
    torch.set_num_threads(1)
    data, training = dict(config["data"]), config["training"]
    data["horizon_steps"] = tuple(data["horizon_steps"])
    source_hashes = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (
            "src/predictive_comm/envs/neighborhood.py",
            "src/predictive_comm/vehicle_data.py",
            "src/predictive_comm/world_models/vehicle.py",
            "src/predictive_comm/world_models/gru.py",
            "src/predictive_comm/evaluation/vehicles.py",
            "scripts/evaluate_vehicle_communication.py",
        )
    }
    results = []
    for seed in seeds:
        print(f"Training vehicle replicate seed={seed}", flush=True)
        result = run_vehicle_seed(seed=seed, output_dir=output_dir, **data, **training)
        results.append(result)
        print(
            json.dumps(
                {
                    name: value["normal"]["complementary"]
                    for name, value in result["methods"].items()
                },
                indent=2,
            ),
            flush=True,
        )
    summary = summarize_replicates(results)
    summary.update(
        {
            "runs": results,
            "configuration": config,
            "source_sha256": source_hashes,
            "config_path": str(args.config),
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "run_at_utc": datetime.now(UTC).isoformat(),
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip(),
            "working_tree_dirty": bool(
                subprocess.run(
                    ["git", "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout
            ),
        }
    )
    path = output_dir / "replication.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Paired preliminary results: {path}")


if __name__ == "__main__":
    main()
