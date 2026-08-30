"""Generate deterministic M1 trajectories from the scripted tracking policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from predictive_comm.data import collect_tracking_trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tracking.yaml"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data_config = config.get("data", {})
    episodes = int(data_config.get("episodes", 16))
    horizon = int(data_config.get("horizon", config["environment"]["max_cycles"]))
    seed = int(data_config.get("seed", config.get("seed", 0)))
    environment = config.get("environment", {})
    output = args.output or Path(
        data_config.get("output", "experiments/artifacts/tracking_trajectories.npz")
    )

    trajectories = collect_tracking_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed,
        environment=environment,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectories.save(output)
    print(
        f"saved {output}: observations={trajectories.observations.shape}, "
        f"actions={trajectories.actions.shape}, "
        f"ground_truth={trajectories.ground_truth_state.shape}"
    )


if __name__ == "__main__":
    main()
