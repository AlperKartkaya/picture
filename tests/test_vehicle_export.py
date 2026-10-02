"""Recorded scene values must be sourced from held-out learned outputs."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from predictive_comm.demo.vehicle_replay import write_vehicle_replay
from predictive_comm.evaluation.vehicles import run_vehicle_seed


def test_export_matches_saved_predictions_and_rejects_changed_artifacts(
    tmp_path: Path,
) -> None:
    torch.set_num_threads(1)
    run_vehicle_seed(
        seed=0,
        output_dir=tmp_path,
        episodes=20,
        horizon=8,
        world_epochs=1,
        communication_epochs=1,
    )
    replay = write_vehicle_replay(tmp_path, tmp_path / "replay.json")
    assert replay["metadata"]["episode_index"] == 16
    assert replay["metadata"]["sensor_range"] == 18
    with np.load(tmp_path / "seed-0-predictions.npz") as outputs:
        for frame in replay["frames"]:
            tick = frame["tick"]
            np.testing.assert_allclose(
                frame["predictionsAfter"],
                outputs["conditioned_predictions"][0, tick] * 20,
            )
            np.testing.assert_array_equal(
                frame["message"]["values"], outputs["conditioned_messages"][0, tick]
            )
            np.testing.assert_array_equal(
                frame["statesBefore"], outputs["conditioned_zero_states"][0, tick]
            )
            assert frame["message"]["total_bytes"] == 110
    with (tmp_path / "seed-0-predictions.npz").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="artifact changed"):
        write_vehicle_replay(tmp_path, tmp_path / "changed.json")


def test_tracked_recording_and_summary_agree_on_provenance() -> None:
    root = Path(__file__).resolve().parents[1]
    replay = json.loads((root / "demo/data/vehicle-evidence.json").read_text())
    summary = json.loads(
        (root / "experiments/vehicle_predictive/results.json").read_text()
    )
    run = next(r for r in summary["runs"] if r["seed"] == replay["metadata"]["seed"])
    assert replay["metadata"]["sources"] == run["provenance"]
    assert replay["metadata"]["horizon_seconds"] == run["horizon_seconds"]
    for result in summary["runs"]:
        metrics = result["methods"]["conditioned"]["normal"]
        assert (
            metrics["receiver_hidden"]["object_ticks"]
            + metrics["receiver_visible"]["object_ticks"]
            == metrics["all"]["object_ticks"]
        )
