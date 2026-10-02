"""Train/test the vehicle-oriented predictive communication study.

The test split is never used for optimization or checkpoint selection. Methods
share a frozen local model and forecast head. Ground truth is supervision only;
all wire payloads derive from causal local observations/predictive states.
"""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from predictive_comm.training import set_seed
from predictive_comm.vehicle_data import (
    collect_neighborhood_trajectories,
)
from predictive_comm.world_models.vehicle import VehicleCommunicator, VehicleWorldModel

METHODS = tuple(VehicleCommunicator.PAYLOAD_DIMS)
HEADER = struct.Struct("<BBIB")


def pack_packet(
    sender: int, receiver: int, tick: int, object_id: int, values: np.ndarray
) -> bytes:
    """Concrete ideal transport format: 7-byte header + little-endian float32."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("payload must be a finite one-dimensional float32 vector")
    if not (
        0 <= sender <= 255
        and 0 <= receiver <= 255
        and 0 <= object_id <= 255
        and 0 <= tick < 2**32
    ):
        raise ValueError("packet header values are out of range")
    return (
        HEADER.pack(sender, receiver, tick, object_id) + array.astype("<f4").tobytes()
    )


def unpack_packet(
    packet: bytes, payload_dim: int
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    if payload_dim < 0 or len(packet) != HEADER.size + payload_dim * 4:
        raise ValueError("packet length does not match the agreed payload schema")
    values = np.frombuffer(packet, dtype="<f4", offset=HEADER.size).copy()
    if not np.isfinite(values).all():
        raise ValueError("received payload contains nonfinite values")
    return HEADER.unpack_from(packet), values


def episode_split(episodes: int) -> tuple[slice, slice, slice]:
    if episodes < 12:
        raise ValueError("at least 12 episodes required for train/validation/test")
    train_end, validation_end = int(episodes * 0.6), int(episodes * 0.8)
    return (
        slice(0, train_end),
        slice(train_end, validation_end),
        slice(validation_end, episodes),
    )


def causal_tracks(observations: np.ndarray, dt: float) -> np.ndarray:
    """Position/velocity/age/valid tracks; finite differences between sightings.

    No simulator truth enters this function. Global coordinates are normalized
    by the same 20m scale as observations; velocities are normalized units/s.
    """
    episodes, time = observations.shape[:2]
    last_position = np.zeros((episodes, 3, 2), dtype=np.float32)
    velocity = np.zeros_like(last_position)
    last_seen = np.full((episodes, 3), -1, dtype=np.int64)
    result = np.zeros((episodes, time, 3, 6), dtype=np.float32)
    for tick in range(time):
        ego = observations[:, tick, :2]
        detections = observations[:, tick, 7:].reshape(episodes, 3, 3)
        visible = detections[..., 2] > 0.5
        position = detections[..., :2] + ego[:, None]
        elapsed = np.maximum(tick - last_seen, 1) * dt
        update_velocity = visible & (last_seen >= 0)
        estimate = (position - last_position) / elapsed[..., None]
        velocity[update_velocity] = estimate[update_velocity]
        last_position[visible] = position[visible]
        last_seen[visible] = tick
        valid = last_seen >= 0
        age_seconds = np.where(valid, (tick - last_seen) * dt, 0)
        result[:, tick, :, :2] = (
            last_position + velocity * age_seconds[..., None]
        ) * valid[..., None]
        result[:, tick, :, 2:4] = velocity
        result[:, tick, :, 4] = np.where(valid, np.minimum(age_seconds / 10, 1), 1)
        result[:, tick, :, 5] = valid
    return result


def receiver_context(
    observations: Tensor, predictions: Tensor, tracks: Tensor
) -> Tensor:
    """16 floats: ego4, predicted first-horizon positions6, visible3, age3."""
    return torch.cat(
        [
            observations[..., :4],
            predictions[..., 0, :].flatten(-2),
            observations[..., 9::3],
            tracks[..., 4],
        ],
        dim=-1,
    )


def _loss(predictions: Tensor, targets: Tensor, visible: Tensor) -> Tensor:
    # One common weighting for every model: hidden-object targets receive weight 2.
    weights = 2 - visible.to(predictions.dtype)
    errors = (predictions - targets).square().mean(dim=(-1, -2))
    return (errors * weights).sum() / weights.sum()


def _fit(
    module: torch.nn.Module,
    train_loss,
    validation_loss,
    epochs: int,
    learning_rate: float,
) -> dict:
    if epochs <= 0 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("positive epochs and finite learning rate required")
    optimizer = torch.optim.Adam(module.parameters(), lr=learning_rate)
    best, chosen = float("inf"), None
    history = []
    for epoch in range(epochs):
        module.train()
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 5)
        optimizer.step()
        module.eval()
        with torch.no_grad():
            validation = float(validation_loss())
        history.append(
            {
                "epoch": epoch + 1,
                "train": float(loss.detach()),
                "validation": validation,
            }
        )
        if validation < best:
            best, chosen = validation, copy.deepcopy(module.state_dict())
            best_epoch = epoch + 1
    if chosen is None:
        raise RuntimeError("training produced no finite validation checkpoint")
    module.load_state_dict(chosen)
    module.eval()
    return {
        "selected_epoch": best_epoch,
        "validation_loss": best,
        "loss_history": history,
    }


def prediction_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    visibility: np.ndarray,
    scenario_ids: np.ndarray,
    coordinate_scale: float,
) -> dict[str, Any]:
    error = (predictions - targets) * coordinate_scale
    distance = np.linalg.norm(error, axis=-1)
    masks = {
        "all": np.ones(visibility[:, :, 0].shape, dtype=bool),
        "receiver_hidden": ~visibility[:, :, 0],
        "complementary": visibility[:, :, 1] & ~visibility[:, :, 0],
        "receiver_visible": visibility[:, :, 0],
    }
    masks.update(
        {
            f"scenario:{scenario}": np.broadcast_to(
                (scenario_ids == scenario)[:, None, None], masks["all"].shape
            )
            for scenario in np.unique(scenario_ids)
        }
    )
    result = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        result[name] = {
            "object_ticks": count,
            "ade_m": float(distance[mask].mean()) if count else None,
            "fde_m": float(distance[..., -1][mask].mean()) if count else None,
            "coordinate_mae_m": float(np.abs(error[mask]).mean()) if count else None,
            "by_horizon_ade_m": distance[mask].mean(0).tolist() if count else None,
        }
    return result


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_vehicle_seed(
    *,
    seed: int,
    output_dir: Path,
    episodes: int = 96,
    horizon: int = 24,
    world_epochs: int = 40,
    communication_epochs: int = 80,
    learning_rate: float = 0.003,
    dt: float = 0.25,
    horizon_steps: tuple[int, ...] = (2, 4, 8),
    sensor_range: float = 18.0,
) -> dict:
    """One independently trained replicate; all methods use its identical test world."""
    set_seed(seed)
    batch = collect_neighborhood_trajectories(
        episodes=episodes,
        horizon=horizon,
        seed=seed * 10000,
        dt=dt,
        horizon_steps=horizon_steps,
        sensor_range=sensor_range,
    )
    train, validation, test = episode_split(episodes)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / f"seed-{seed}-trajectories.npz"
    batch.save(trajectory_path)
    obs = torch.from_numpy(batch.observations)
    actions = torch.from_numpy(batch.actions)
    targets = torch.from_numpy(batch.targets)
    visible = torch.from_numpy(batch.visibility)
    world = VehicleWorldModel(num_horizons=len(horizon_steps))
    world_fit = _fit(
        world,
        lambda: _loss(
            world(obs[train], actions[train]).predictions,
            targets[train, :, None],
            visible[train],
        ),
        lambda: _loss(
            world(obs[validation], actions[validation]).predictions,
            targets[validation, :, None],
            visible[validation],
        ),
        world_epochs,
        learning_rate,
    )
    world.requires_grad_(False)
    with torch.no_grad():
        local = world(obs, actions)
    sender_states, receiver_states = (
        local.object_states[:, :, 1],
        local.object_states[:, :, 0],
    )
    tracks = torch.from_numpy(causal_tracks(batch.observations[:, :, 1], dt))
    receiver_tracks = torch.from_numpy(causal_tracks(batch.observations[:, :, 0], dt))
    context = receiver_context(
        obs[:, :, 0], local.predictions[:, :, 0], receiver_tracks
    )
    # Roundtrip the entire backchannel through float32 schema before sender consumption.
    delivered_context = torch.from_numpy(
        np.stack(
            [
                np.stack(
                    [
                        unpack_packet(pack_packet(0, 1, t, 255, frame), 16)[1]
                        for t, frame in enumerate(episode)
                    ]
                )
                for episode in context.numpy()
            ]
        )
    )
    communicators, fits, outputs = {}, {}, {}
    metrics = {}
    for method in METHODS:
        set_seed(seed + 100)  # Same initialization for equal-shaped fusion networks.
        communicator = VehicleCommunicator(
            method, first_horizon_seconds=dt * horizon_steps[0]
        )

        def predict(part, intervention="normal", permutation=None, model=communicator):
            updated, message, selection = model(
                receiver_states[part],
                sender_states[part],
                delivered_context[part],
                obs[part, :, 1],
                tracks[part],
                intervention=intervention,
                permutation=permutation,
            )
            return world.predict(updated), updated, message, selection

        fits[method] = _fit(
            communicator,
            lambda: _loss(predict(train)[0], targets[train], visible[train, :, 0]),
            lambda: _loss(
                predict(validation)[0], targets[validation], visible[validation, :, 0]
            ),
            communication_epochs,
            learning_rate,
        )
        with torch.no_grad():
            predictions, updated, payload, selected = predict(test)
        # Receiver consumes decoded wire bytes, not a float64 transport.
        decoded_payload = np.empty_like(payload.numpy())
        decoded_selection = np.zeros_like(selected.numpy())
        sizes = []
        for e in range(decoded_payload.shape[0]):
            for tick in range(horizon):
                if method == "none":
                    decoded_payload[e, tick] = 0
                    sizes.append(0)
                    continue
                object_id = (
                    int(selected[e, tick].argmax())
                    if selected[e, tick].sum() > 0
                    else 255
                )
                packet = pack_packet(1, 0, tick, object_id, payload[e, tick].numpy())
                header, values = unpack_packet(packet, payload.shape[-1])
                decoded_payload[e, tick] = values
                if header[3] != 255:
                    decoded_selection[e, tick, header[3]] = 1
                sizes.append(len(packet))
        with torch.no_grad():
            updated = communicator.fusion(
                receiver_states[test],
                context[test],
                torch.from_numpy(decoded_payload),
                torch.from_numpy(decoded_selection),
            )
            predictions = world.predict(updated)
        forward_bytes = 0 if method == "none" else sizes[0]
        reverse_bytes = 71 if method in {"conditioned", "innovation"} else 0
        metrics[method] = {
            "normal": prediction_metrics(
                predictions.numpy(),
                batch.targets[test],
                batch.visibility[test],
                batch.scenario_ids[test],
                batch.coordinate_scale,
            ),
            "wire": {
                "forward_bytes_per_tick": forward_bytes,
                "context_bytes_per_tick": reverse_bytes,
                "total_bytes_per_tick": forward_bytes + reverse_bytes,
                "counterfactual_context_charge_bytes_per_tick": forward_bytes
                + (71 if method == "bottleneck" else reverse_bytes),
                "ticks_per_second": 1 / dt,
            },
            "parameters": sum(p.numel() for p in communicator.parameters()),
            "selection_counts": selected.sum(dim=(0, 1)).tolist(),
        }
        interventions = {}
        if method in {"conditioned", "bottleneck"}:
            permutation = torch.arange(episodes - test.start).roll(1)
            for intervention in ("zero", "shuffle", "context_shuffle"):
                if intervention == "context_shuffle" and method != "conditioned":
                    continue
                with torch.no_grad():
                    changed, changed_states, _, _ = predict(
                        test, intervention, permutation
                    )
                interventions[f"{intervention}_predictions"] = changed.numpy()
                interventions[f"{intervention}_states"] = changed_states.numpy()
                metrics[method][intervention] = prediction_metrics(
                    changed.numpy(),
                    batch.targets[test],
                    batch.visibility[test],
                    batch.scenario_ids[test],
                    batch.coordinate_scale,
                )
        communicators[method] = communicator
        outputs[method] = {
            "predictions": predictions.numpy(),
            "states": updated.numpy(),
            "messages": payload.numpy(),
            "selection": selected.numpy(),
            **interventions,
        }
    checkpoint_path = output_dir / f"seed-{seed}-models.pt"
    torch.save(
        {
            "schema": "vehicle-predictive/v1",
            "world": world.state_dict(),
            "communication": {
                name: module.state_dict() for name, module in communicators.items()
            },
            "num_horizons": len(horizon_steps),
            "seed": seed,
        },
        checkpoint_path,
    )
    prediction_path = output_dir / f"seed-{seed}-predictions.npz"
    np.savez_compressed(
        prediction_path,
        embeddings=local.embeddings[test].numpy(),
        latent=local.latent[test].numpy(),
        local_states=local.object_states[test].numpy(),
        local_predictions=local.predictions[test].numpy(),
        context=context[test].numpy(),
        **{
            f"{method}_{field}": value
            for method, output in outputs.items()
            for field, value in output.items()
        },
    )
    result = {
        "schema": "vehicle-predictive/v1",
        "seed": seed,
        "split": {
            "train": [0, train.stop],
            "validation": [validation.start, validation.stop],
            "test": [test.start, episodes],
        },
        "target": "global pedestrian future positions",
        "coordinate_unit": "metres in the scripted particle fixture",
        "horizon_steps": list(horizon_steps),
        "horizon_seconds": [dt * h for h in horizon_steps],
        "coordinate_scale": batch.coordinate_scale,
        "environment": {"sensor_range": sensor_range, "dt": dt},
        "world_model_parameters": sum(p.numel() for p in world.parameters()),
        "methods": metrics,
        "training": {"world": world_fit, "communication": fits},
        "provenance": {
            name: {"path": str(path), "sha256": _hash(path)}
            for name, path in [
                ("trajectories", trajectory_path),
                ("checkpoint", checkpoint_path),
                ("predictions", prediction_path),
            ]
        },
        "limitations": [
            "scripted MPE2 particles, not driving-control or physical-vehicle evidence",
            (
                "known object identity, exact visible positions "
                "and a common global coordinate frame"
            ),
            "ideal synchronous float32 transport, no latency/loss/radio measurement",
            (
                "per-tick object-state fusion; "
                "no feedback into the next local GRU update"
            ),
            (
                "small synthetic in-distribution test; "
                "no external dataset/generalization evidence"
            ),
        ],
    }
    (output_dir / f"seed-{seed}-metrics.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def summarize_replicates(results: list[dict]) -> dict:
    """Descriptive paired seed summaries, not significance or population claims."""
    if not results or len({result["seed"] for result in results}) != len(results):
        raise ValueError("replicates must have distinct seeds")
    summary = {}
    for subset in ("all", "receiver_hidden", "complementary", "receiver_visible"):
        methods = {}
        for method in METHODS:
            values = [r["methods"][method]["normal"][subset]["ade_m"] for r in results]
            methods[method] = {
                "ade_mean_m": float(np.mean(values))
                if all(v is not None for v in values)
                else None,
                "ade_by_seed_m": values,
                "ade_sample_std_m": float(np.std(values, ddof=1))
                if len(values) > 1 and all(v is not None for v in values)
                else None,
            }
        paired = [
            (
                r["methods"]["conditioned"]["normal"][subset]["ade_m"]
                - r["methods"]["bottleneck"]["normal"][subset]["ade_m"]
            )
            if (
                r["methods"]["conditioned"]["normal"][subset]["ade_m"] is not None
                and r["methods"]["bottleneck"]["normal"][subset]["ade_m"] is not None
            )
            else None
            for r in results
        ]
        summary[subset] = {
            "methods": methods,
            "b6_minus_b4_by_seed_m": paired,
            "b6_minus_b4_mean_m": float(np.mean(paired))
            if all(p is not None for p in paired)
            else None,
        }
    return {
        "schema": "vehicle-predictive-replication/v1",
        "seeds": [r["seed"] for r in results],
        "summary": summary,
        "note": (
            "Descriptive preliminary replicas; lower ADE is better. "
            "Context charges are separate from prediction accuracy."
        ),
    }
