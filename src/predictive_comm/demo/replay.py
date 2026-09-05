"""Export recorded scientific artifacts as a deterministic visual replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from predictive_comm.data import TrajectoryBatch
from predictive_comm.evaluation.m3_baselines import (
    _FusionRegressor,
    _next_target,
    _receiver_context,
    _receiver_no_communication,
    _sender_local_track,
)
from predictive_comm.evaluation.m4_learned import ReceiverConditionedMessageModel
from predictive_comm.world_models import LocalPredictiveGRU

SCHEMA = "predictive-comm-replay/v1"
SENDER_INDEX = 0
RECEIVER_INDEX = 1
DT = 0.1

_METHODS = (
    ("none", "No communication", "Nothing crosses the link."),
    ("raw", "Raw observation", "A's seven local observation values."),
    (
        "structured",
        "Structured state",
        "A's causal target position and velocity estimate.",
    ),
    ("full", "Full predictive state", "A's complete 64-value GRU state."),
    (
        "bottleneck",
        "Fixed learned bottleneck",
        "A learned seven-value projection of A's GRU state.",
    ),
    (
        "innovation",
        "Explicit innovation",
        "The difference between A's target track and B's last-known position.",
    ),
    (
        "conditioned",
        "Receiver-conditioned message",
        "A learned seven-value message constructed using A's state and B's context.",
    ),
)


def build_hidden_motion_replay(
    *,
    trajectory_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    episode: int = 102,
) -> dict[str, Any]:
    """Build a replay where the sender sees a target hidden from the receiver."""
    return _build_replay(
        trajectory_path=trajectory_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        episode=episode,
        start_tick=0,
        end_tick=None,
        scenario="Hidden motion",
        scenario_summary=(
            "Agent A sees the moving target while Agent B's sensor cannot."
        ),
        visibility_requirement="sender_only",
    )


def build_receiver_already_sees_replay(
    *,
    trajectory_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    episode: int = 123,
) -> dict[str, Any]:
    """Build a replay where B sees the target and A's message can be redundant."""
    return _build_replay(
        trajectory_path=trajectory_path,
        checkpoint_path=checkpoint_path,
        metrics_path=metrics_path,
        episode=episode,
        start_tick=12,
        end_tick=None,
        scenario="Receiver already sees",
        scenario_summary=(
            "Agent B gains direct target visibility while Agent A remains blind."
        ),
        visibility_requirement="receiver_only",
    )


def _build_replay(
    *,
    trajectory_path: Path,
    checkpoint_path: Path,
    metrics_path: Path,
    episode: int,
    start_tick: int,
    end_tick: int | None,
    scenario: str,
    scenario_summary: str,
    visibility_requirement: str,
) -> dict[str, Any]:
    """Build one synchronized replay using the recorded communication artifacts."""
    trajectories = TrajectoryBatch.load(str(trajectory_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metrics = json.loads(metrics_path.read_text())
    stop = trajectories.horizon if end_tick is None else end_tick
    _validate_inputs(
        trajectories,
        checkpoint,
        episode,
        start_tick=start_tick,
        end_tick=stop,
        visibility_requirement=visibility_requirement,
    )

    model = LocalPredictiveGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["world_model_state_dict"])
    model.eval()
    observations = torch.from_numpy(trajectories.observations)
    actions = torch.from_numpy(trajectories.actions)
    with torch.no_grad():
        world_output = model(observations, actions)
    sender_latents = world_output.latent[:, :, SENDER_INDEX]

    context = _receiver_context(trajectories, RECEIVER_INDEX)
    receiver_last_known = context[..., 7:].numpy()
    no_communication = _receiver_no_communication(trajectories, RECEIVER_INDEX)
    sender_track = _sender_local_track(
        trajectories,
        sender_index=SENDER_INDEX,
        receiver_index=RECEIVER_INDEX,
        dt=DT,
    )
    target_next = _next_target(trajectories, DT)
    sender_velocity = _causal_track_velocity(trajectories, sender_track)

    full_model = _restore_fusion(checkpoint, "B3 full world representation")
    bottleneck_model = _restore_fusion(checkpoint, "B4 fixed learned bottleneck")
    conditioned_model = _restore_conditioned(checkpoint)
    with torch.no_grad():
        full_prediction = full_model(context, sender_latents).numpy()
        bottleneck_prediction = bottleneck_model(context, sender_latents).numpy()
        bottleneck_messages = bottleneck_model.message_projection(
            sender_latents
        ).numpy()
        conditioned_messages = conditioned_model.compose_message(
            context, sender_latents
        )
        conditioned_prediction = conditioned_model.predict_from_message(
            context, conditioned_messages
        ).numpy()

    method_metrics = {_method_id(item["name"]): item for item in metrics["baselines"]}
    methods = [
        {
            "id": method_id,
            "label": label,
            "description": description,
            "payload_bytes": int(method_metrics[method_id]["message_bytes"]),
            "aggregate_sender_only_mae": float(
                method_metrics[method_id]["complementary_position_mae"]
            ),
            "aggregate_validation_mae": float(
                method_metrics[method_id]["position_mae"]
            ),
        }
        for method_id, label, description in _METHODS
    ]

    frames = []
    for local_tick, tick in enumerate(range(start_tick, stop)):
        truth = trajectories.ground_truth_state[episode, tick]
        sender_observation = trajectories.observations[episode, tick, SENDER_INDEX]
        receiver_observation = trajectories.observations[episode, tick, RECEIVER_INDEX]
        before = no_communication[episode, tick]
        predictions = {
            "none": before,
            "raw": sender_track[episode, tick],
            "structured": sender_track[episode, tick],
            "full": full_prediction[episode, tick],
            "bottleneck": bottleneck_prediction[episode, tick],
            "innovation": sender_track[episode, tick],
            "conditioned": conditioned_prediction[episode, tick],
        }
        messages = {
            "none": np.empty(0, dtype=np.float32),
            "raw": sender_observation,
            "structured": np.concatenate(
                [sender_track[episode, tick], sender_velocity[episode, tick]]
            ),
            "full": sender_latents[episode, tick].numpy(),
            "bottleneck": bottleneck_messages[episode, tick],
            "innovation": (
                sender_track[episode, tick] - receiver_last_known[episode, tick]
            ),
            "conditioned": conditioned_messages[episode, tick].numpy(),
        }
        local_prediction = world_output.predictions[episode, tick].numpy()
        method_frames = {
            method_id: _method_frame(
                method_id=method_id,
                before=before,
                after=predictions[method_id],
                truth=target_next[episode, tick],
                message=messages[method_id],
                payload_bytes=int(method_metrics[method_id]["message_bytes"]),
                sender_visible=bool(
                    trajectories.visibility[episode, tick, SENDER_INDEX]
                ),
            )
            for method_id, _, _ in _METHODS
        }
        frames.append(
            {
                "tick": local_tick,
                "source_tick": tick,
                "time_s": _number(tick * DT),
                "ground_truth": {
                    "target": _vector(truth[:2]),
                    "target_next": _vector(target_next[episode, tick]),
                    "target_velocity": _vector(truth[2:4]),
                },
                "agents": {
                    "sender": _agent_frame(
                        label="Agent A",
                        role="sender",
                        position=truth[4:6],
                        observation=sender_observation,
                        visible=bool(
                            trajectories.visibility[episode, tick, SENDER_INDEX]
                        ),
                        belief=sender_track[episode, tick],
                        local_prediction=local_prediction[SENDER_INDEX],
                        world_state=world_output.latent[episode, tick, SENDER_INDEX],
                    ),
                    "receiver": _agent_frame(
                        label="Agent B",
                        role="receiver",
                        position=truth[6:8],
                        observation=receiver_observation,
                        visible=bool(
                            trajectories.visibility[episode, tick, RECEIVER_INDEX]
                        ),
                        belief=receiver_last_known[episode, tick],
                        local_prediction=local_prediction[RECEIVER_INDEX],
                        world_state=world_output.latent[episode, tick, RECEIVER_INDEX],
                    ),
                },
                "information_gap": bool(
                    trajectories.visibility[episode, tick, SENDER_INDEX]
                    and not trajectories.visibility[episode, tick, RECEIVER_INDEX]
                ),
                "methods": method_frames,
            }
        )

    return {
        "schema": SCHEMA,
        "metadata": {
            "scenario": scenario,
            "scenario_summary": scenario_summary,
            "episode": episode,
            "source_tick_start": start_tick,
            "source_tick_end": stop - 1,
            "seed": int(metrics["seed"]),
            "dt": DT,
            "source_trajectory": _display_path(trajectory_path),
            "source_checkpoint": _display_path(checkpoint_path),
            "source_metrics": _display_path(metrics_path),
            "source_git_commit": metrics["git_commit"],
            "evidence_boundary": (
                "Recorded two-agent software fixture with constant-velocity target, "
                "scripted agent motion, one-step predictions, and no modeled radio "
                "latency or uncertainty."
            ),
            "receiver_context_assumption": metrics["receiver_context_assumption"],
        },
        "world": {"limit": 2.0, "sensor_range": 0.6},
        "representation": {
            "local_world_state_values": int(checkpoint["model_config"]["latent_dim"]),
            "semantic_probe_data_available": False,
            "note": (
                "Learned channels are inspectable as values and ablations only; "
                "no semantic probes currently justify labels such as velocity."
            ),
        },
        "methods": methods,
        "frames": frames,
    }


def write_replay(
    output_path: Path,
    *,
    scenario_id: str = "hidden_motion",
    **kwargs: Any,
) -> dict[str, Any]:
    """Build and write a replay as formatted JSON."""
    builders = {
        "hidden_motion": build_hidden_motion_replay,
        "receiver_already_sees": build_receiver_already_sees_replay,
    }
    try:
        builder = builders[scenario_id]
    except KeyError as error:
        raise ValueError(f"unknown replay scenario: {scenario_id}") from error
    replay = builder(**kwargs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(replay, indent=2) + "\n")
    return replay


def _restore_fusion(checkpoint: dict[str, Any], name: str) -> _FusionRegressor:
    payload = checkpoint["fusion_models"][name]
    model = _FusionRegressor(
        latent_dim=int(checkpoint["model_config"]["latent_dim"]),
        bottleneck_dim=payload["bottleneck_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _restore_conditioned(checkpoint: dict[str, Any]) -> ReceiverConditionedMessageModel:
    payload = checkpoint["receiver_conditioned"]
    model = ReceiverConditionedMessageModel(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _agent_frame(
    *,
    label: str,
    role: str,
    position: np.ndarray,
    observation: np.ndarray,
    visible: bool,
    belief: np.ndarray,
    local_prediction: np.ndarray,
    world_state: torch.Tensor,
) -> dict[str, Any]:
    predicted_observation = local_prediction
    predicted_target = predicted_observation[:2] + predicted_observation[4:6]
    observed_target = position + observation[4:6] if visible else None
    return {
        "label": label,
        "role": role,
        "position": _vector(position),
        "visible": visible,
        "observed_target": _vector(observed_target)
        if observed_target is not None
        else None,
        "belief_target": _vector(belief),
        "local_model_target_projection": _vector(predicted_target),
        "world_state": _vector(world_state),
        "observation": _vector(observation),
    }


def _method_frame(
    *,
    method_id: str,
    before: np.ndarray,
    after: np.ndarray,
    truth: np.ndarray,
    message: np.ndarray,
    payload_bytes: int,
    sender_visible: bool,
) -> dict[str, Any]:
    sent = method_id != "none"
    return {
        "message": {
            "sent": sent,
            "available_from_sensor": sender_visible,
            "payload_bytes": payload_bytes,
            "values": _vector(message),
        },
        "receiver_prediction_before": _vector(before),
        "receiver_prediction_after": _vector(after),
        "error_before_mae": _mae(before, truth),
        "error_after_mae": _mae(after, truth),
        "error_before_distance": _distance(before, truth),
        "error_after_distance": _distance(after, truth),
        "improvement_mae": _number(_mae(before, truth) - _mae(after, truth)),
    }


def _causal_track_velocity(
    trajectories: TrajectoryBatch, sender_track: np.ndarray
) -> np.ndarray:
    velocities = np.zeros_like(sender_track)
    for episode in range(trajectories.num_episodes):
        previous: np.ndarray | None = None
        for tick in range(trajectories.horizon):
            if trajectories.visibility[episode, tick, SENDER_INDEX]:
                current = sender_track[episode, tick]
                if previous is not None:
                    velocities[episode, tick] = (current - previous) / np.float32(DT)
                previous = current.copy()
            elif tick:
                velocities[episode, tick] = velocities[episode, tick - 1]
    return velocities


def _method_id(name: str) -> str:
    prefixes = {
        "B0": "none",
        "B1": "raw",
        "B2": "structured",
        "B3": "full",
        "B4": "bottleneck",
        "B5": "innovation",
        "B6": "conditioned",
    }
    return prefixes[name.split()[0]]


def _validate_inputs(
    trajectories: TrajectoryBatch,
    checkpoint: dict[str, Any],
    episode: int,
    *,
    start_tick: int,
    end_tick: int,
    visibility_requirement: str,
) -> None:
    if not 0 <= episode < trajectories.num_episodes:
        raise ValueError(f"episode {episode} is outside the trajectory artifact")
    required = {
        "model_config",
        "world_model_state_dict",
        "fusion_models",
        "receiver_conditioned",
    }
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"checkpoint is missing replay data: {sorted(missing)}")
    if not 0 <= start_tick < end_tick <= trajectories.horizon:
        raise ValueError("replay tick window is outside the trajectory artifact")
    sender = trajectories.visibility[episode, start_tick:end_tick, SENDER_INDEX]
    receiver = trajectories.visibility[episode, start_tick:end_tick, RECEIVER_INDEX]
    requirements = {
        "sender_only": sender & ~receiver,
        "receiver_only": ~sender & receiver,
    }
    if visibility_requirement not in requirements:
        raise ValueError(f"unknown visibility requirement: {visibility_requirement}")
    if not requirements[visibility_requirement].any():
        raise ValueError(f"episode window has no {visibility_requirement} transition")


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _vector(values: np.ndarray | torch.Tensor) -> list[float]:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return [_number(float(value)) for value in np.asarray(values).reshape(-1)]


def _number(value: float) -> float:
    return round(float(value), 6)


def _mae(prediction: np.ndarray, truth: np.ndarray) -> float:
    return _number(np.mean(np.abs(prediction - truth)))


def _distance(prediction: np.ndarray, truth: np.ndarray) -> float:
    return _number(np.linalg.norm(prediction - truth))
