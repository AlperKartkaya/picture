"""Export actual held-out vehicle-model tensors, never a scripted success case."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from predictive_comm.evaluation.vehicles import pack_packet, unpack_packet
from predictive_comm.vehicle_data import NeighborhoodBatch


def write_vehicle_replay(run_dir: Path, output_path: Path, *, seed: int = 0) -> dict:
    metrics_path = run_dir / f"seed-{seed}-metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("schema") != "vehicle-predictive/v1":
        raise ValueError("unsupported vehicle evaluation schema")
    for source in metrics["provenance"].values():
        path = Path(source["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"artifact changed since evaluation: {path}")
    batch = NeighborhoodBatch.load(metrics["provenance"]["trajectories"]["path"])
    test_start, test_end = metrics["split"]["test"]
    # Fixed display rule: FIRST held-out occluded-crossing episode,
    # FIRST complementary tick >=2, independent of the size/sign of message benefit.
    candidates = np.flatnonzero(
        batch.scenario_ids[test_start:test_end] == "occluded_crossing"
    )
    if not len(candidates):
        raise ValueError("no occluded-crossing episode in the held-out split")
    local_episode = int(candidates[0])
    episode = local_episode + test_start
    focused = np.flatnonzero(
        batch.visibility[episode, :, 1, 0] & ~batch.visibility[episode, :, 0, 0]
    )
    focused = focused[focused >= 2]
    if not len(focused):
        raise ValueError("no complementary tick after two history steps")
    with np.load(
        metrics["provenance"]["predictions"]["path"], allow_pickle=False
    ) as arrays:
        frames = []
        for tick in range(batch.horizon):
            observations = batch.observations[episode, tick]
            egos = []
            for agent in range(2):
                pose = observations[agent, :4] * batch.coordinate_scale
                egos.append(
                    dict(
                        zip(
                            ("x", "z", "vx", "vz"),
                            (float(v) for v in pose),
                            strict=True,
                        )
                    )
                )
            objects = []
            for slot in range(3):
                p, v = (
                    batch.object_positions[episode, tick, slot],
                    batch.object_velocities[episode, tick, slot],
                )
                objects.append(
                    {
                        "x": float(p[0]),
                        "z": float(p[1]),
                        "vx": float(v[0]),
                        "vz": float(v[1]),
                        "visibleA": bool(batch.visibility[episode, tick, 0, slot]),
                        "visibleB": bool(batch.visibility[episode, tick, 1, slot]),
                    }
                )
            selected = int(
                arrays["conditioned_selection"][local_episode, tick].argmax()
            )
            packet = pack_packet(
                1,
                0,
                tick,
                selected,
                arrays["conditioned_messages"][local_episode, tick],
            )
            header, decoded = unpack_packet(packet, 8)
            context_packet = pack_packet(
                0, 1, tick, 255, arrays["context"][local_episode, tick]
            )
            _, decoded_context = unpack_packet(context_packet, 16)
            frames.append(
                {
                    "tick": tick,
                    "a": egos[0],
                    "b": egos[1],
                    "objects": objects,
                    "observationA": observations[0].tolist(),
                    "observationB": observations[1].tolist(),
                    "embeddingA": arrays["embeddings"][local_episode, tick, 0].tolist(),
                    "embeddingB": arrays["embeddings"][local_episode, tick, 1].tolist(),
                    "statesBefore": arrays["conditioned_zero_states"][
                        local_episode, tick
                    ].tolist(),
                    "statesAfter": arrays["conditioned_states"][
                        local_episode, tick
                    ].tolist(),
                    "statesB": arrays["local_states"][local_episode, tick, 1].tolist(),
                    "predictionsBefore": (
                        arrays["conditioned_zero_predictions"][local_episode, tick]
                        * batch.coordinate_scale
                    ).tolist(),
                    "predictionsAfter": (
                        arrays["conditioned_predictions"][local_episode, tick]
                        * batch.coordinate_scale
                    ).tolist(),
                    "baselinePredictions": (
                        arrays["none_predictions"][local_episode, tick]
                        * batch.coordinate_scale
                    ).tolist(),
                    "truthFuture": (
                        batch.targets[episode, tick] * batch.coordinate_scale
                    ).tolist(),
                    "message": {
                        "object_id": header[3],
                        "values": decoded.tolist(),
                        "forward_bytes": len(packet),
                        "context_values": decoded_context.tolist(),
                        "context_bytes": len(context_packet),
                        "total_bytes": len(packet) + len(context_packet),
                    },
                }
            )
    bounds = batch.blocker_bounds[episode]
    replay = {
        "schema": "vehicle-predictive-replay/v1",
        "metadata": {
            "seed": seed,
            "episode_index": episode,
            "episode_seed": int(batch.episode_seeds[episode]),
            "scenario": str(batch.scenario_ids[episode]),
            "focus_tick": int(focused[0]),
            "focus_object_id": 0,
            "dt": batch.dt,
            "sensor_range": metrics["environment"]["sensor_range"],
            "horizon_seconds": metrics["horizon_seconds"],
            "sources": metrics["provenance"],
            "split": "locked held-out test",
            "display_rule": (
                "first test occluded-crossing episode; first complementary tick >=2, "
                "not selected by prediction improvement"
            ),
            "comparison": (
                "same B6 weights and world; zero payload+selector "
                "versus normal message, not B0"
            ),
            "limitations": metrics["limitations"],
        },
        "blocker": dict(
            zip(("x", "z", "halfX", "halfZ"), (float(v) for v in bounds), strict=True)
        ),
        "frames": frames,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(replay, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return replay
