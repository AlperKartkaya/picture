"""Print one concrete observation-to-prediction world-model trace."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from predictive_comm.data import TrajectoryBatch, collect_tracking_trajectories
from predictive_comm.training import set_seed
from predictive_comm.world_models import LocalPredictiveGRU


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/world_model/gru.yaml")
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional .npz trajectory artifact; otherwise make a two-step example.",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text()) or {}
    data_config = config.get("data", {})
    environment = config.get("environment", {})
    seed = int(data_config.get("seed", config.get("seed", 0)))
    set_seed(seed)

    if args.data is None:
        trajectories = collect_tracking_trajectories(
            episodes=1,
            horizon=2,
            seed=seed,
            environment=environment,
        )
        source = "fresh two-step fixture"
    else:
        trajectories = TrajectoryBatch.load(str(args.data))
        source = str(args.data)

    model_config = dict(config["model"])
    # Make the script useful for old local YAML files written before the
    # encoder -> embedding terminology change.
    if "embedding_dim" not in model_config and "encoder_dim" in model_config:
        model_config["embedding_dim"] = model_config.pop("encoder_dim")
    model = LocalPredictiveGRU(**model_config).to(args.device)
    model.eval()

    observations = torch.from_numpy(trajectories.observations[:1]).to(args.device)
    actions = torch.from_numpy(trajectories.actions[:1]).to(args.device)
    targets = torch.from_numpy(trajectories.next_observations[:1]).to(args.device)
    with torch.no_grad():
        output = model(observations, actions)
        one_projected = output.embedding_pre_activations[0, 0, 0]
        one_embedding = output.observation_embeddings[0, 0, 0]

    print("World-model trace")
    print("==================")
    print(f"source: {source}")
    print("formula: embedding = ReLU(observation @ W.T + b)")
    print()
    _print_shape("observation", observations)
    _print_shape("action", actions)
    _print_shape("linear projection", output.embedding_pre_activations)
    _print_shape("observation embedding", output.observation_embeddings)
    _print_shape("embedding + action", output.recurrent_inputs)
    _print_shape("GRU predictive state", output.latent)
    _print_shape("next-observation prediction", output.predictions)
    print()
    print("one observation [agent 0, tick 0]:")
    print(_values(observations[0, 0, 0]))
    print("linear projection before ReLU:")
    print(_values(one_projected))
    print("embedding after ReLU:")
    print(_values(one_embedding))
    print("target next observation [agent 0, tick 0]:")
    print(_values(targets[0, 0, 0]))
    print("predicted next observation [agent 0, tick 0]:")
    print(_values(output.predictions[0, 0, 0]))
    print()
    print("learned parameter counts:")
    print(f"  observation projection: {_parameter_count(model.observation_embedding)}")
    print(f"  GRU predictive memory:  {_parameter_count(model.gru)}")
    print(f"  prediction head:        {_parameter_count(model.prediction_head)}")
    print(f"  total:                  {_parameter_count(model)}")
    print()
    print(
        "No pretrained encoder is used: every listed parameter belongs to this "
        "small project-owned model."
    )


def _print_shape(name: str, tensor: torch.Tensor) -> None:
    print(f"{name:28s} shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


def _values(tensor: torch.Tensor) -> str:
    values = tensor.detach().cpu().numpy().astype(np.float64)
    return np.array2string(values, precision=3, suppress_small=True)


def _parameter_count(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


if __name__ == "__main__":
    main()
