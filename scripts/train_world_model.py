"""Train and inspect the small M1 recurrent world model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from predictive_comm.data import TrajectoryBatch, collect_tracking_trajectories
from predictive_comm.training import set_seed, train_world_model
from predictive_comm.visualization import plot_rollout
from predictive_comm.world_models import LocalPredictiveGRU


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/world_model/gru.yaml")
    )
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/artifacts")
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    data_config = config.get("data", {})
    data_path = args.data or Path(
        data_config.get("path", "experiments/artifacts/tracking_trajectories.npz")
    )
    if data_path.exists():
        trajectories = TrajectoryBatch.load(data_path)
    else:
        environment = config.get("environment", {})
        trajectories = collect_tracking_trajectories(
            episodes=int(data_config.get("episodes", 16)),
            horizon=int(data_config.get("horizon", 32)),
            seed=int(data_config.get("seed", 0)),
            environment=environment,
        )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        trajectories.save(data_path)

    model_config = config["model"]
    training_config = config["training"]
    set_seed(int(data_config.get("seed", 0)))
    model = LocalPredictiveGRU(**model_config)
    result = train_world_model(
        model,
        trajectories,
        epochs=int(training_config.get("epochs", 20)),
        learning_rate=float(training_config.get("learning_rate", 1e-3)),
        validation_fraction=float(config.get("validation_fraction", 0.25)),
        device=args.device,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "gru_world_model.pt"
    torch.save(
        {
            "model_config": model_config,
            "state_dict": model.state_dict(),
            "train_losses": result.train_losses,
            "validation_losses": result.validation_losses,
        },
        checkpoint_path,
    )
    model.eval()
    rollout_episode = result.validation_start
    observations = torch.from_numpy(
        trajectories.observations[rollout_episode : rollout_episode + 1, 0]
    ).to(args.device)
    actions = torch.from_numpy(
        trajectories.actions[rollout_episode : rollout_episode + 1]
    ).to(args.device)
    with torch.no_grad():
        predicted = model.predict_rollout(observations, actions)[0].cpu().numpy()
    actual = trajectories.next_observations[rollout_episode]
    position_mae = np.mean(np.abs(predicted[:, 0, :2] - actual[:, 0, :2]), axis=1)
    plot_path = plot_rollout(
        initial_observation=trajectories.observations[rollout_episode, 0],
        actions=trajectories.actions[rollout_episode],
        actual_next_observations=trajectories.next_observations[rollout_episode],
        predicted_next_observations=predicted,
        output_path=output_dir / "gru_rollout.png",
    )
    print(
        f"trained {len(result.train_losses)} epochs: "
        f"train_loss_first={result.train_losses[0]:.6f}, "
        f"train_loss={result.train_losses[-1]:.6f}, "
        f"validation_loss={result.validation_losses[-1]:.6f}"
    )
    print(
        f"rollout_episode={rollout_episode}, position_mae_first={position_mae[0]:.6f}, "
        f"position_mae_last={position_mae[-1]:.6f}"
    )
    print(f"checkpoint={checkpoint_path}, rollout_plot={plot_path}")


if __name__ == "__main__":
    main()
