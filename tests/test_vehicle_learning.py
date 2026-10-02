"""Causal learning, transport, split isolation and true state-fusion checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from predictive_comm.evaluation import vehicles
from predictive_comm.vehicle_data import collect_neighborhood_trajectories
from predictive_comm.world_models.vehicle import VehicleCommunicator, VehicleWorldModel


def test_local_vehicle_states_are_agent_independent_and_prefix_causal() -> None:
    torch.manual_seed(3)
    world = VehicleWorldModel().eval()
    observations, actions = torch.randn(2, 5, 2, 16), torch.randn(2, 5, 2, 2)
    first = world(observations, actions)
    altered = observations.clone()
    altered[:, :, 1] += 100
    other = world(altered, actions)
    assert torch.equal(first.object_states[:, :, 0], other.object_states[:, :, 0])
    prefix = world(observations[:, :3], actions[:, :3])
    torch.testing.assert_close(first.predictions[:, :3], prefix.predictions)
    assert first.predictions.shape == (2, 5, 2, 3, 3, 2)


def test_message_changes_learned_state_before_shared_prediction_head() -> None:
    torch.manual_seed(4)
    world = VehicleWorldModel().eval()
    communicator = VehicleCommunicator("conditioned")
    # Enable a known nonzero fusion path, independent of stochastic training outcomes.
    torch.nn.init.constant_(communicator.fusion.update[-1].weight, 0.02)
    sender, receiver = torch.randn(2, 3, 3, 16), torch.randn(2, 3, 3, 16)
    context, observation, tracks = (
        torch.randn(2, 3, 16),
        torch.randn(2, 3, 16),
        torch.randn(2, 3, 3, 6),
    )
    updated, payload, selected = communicator(
        receiver, sender, context, observation, tracks
    )
    assert payload.shape == (2, 3, 8)
    torch.testing.assert_close(selected.sum(-1), torch.ones(2, 3))
    loss = world.predict(updated).square().mean()
    loss.backward()
    assert communicator.selector[0].weight.grad.abs().sum() > 0
    assert communicator.encoder[0].weight.grad.abs().sum() > 0
    communicator.eval()
    with torch.no_grad():
        normal = communicator(receiver, sender, context, observation, tracks)[0]
        zero = communicator(
            receiver, sender, context, observation, tracks, intervention="zero"
        )[0]
    assert not torch.equal(normal, zero)
    assert not torch.equal(world.predict(normal), world.predict(zero))


def test_wire_roundtrip_and_actual_context_charge() -> None:
    values = np.arange(8, dtype=np.float32) / 7
    packet = vehicles.pack_packet(1, 0, 12, 2, values)
    header, decoded = vehicles.unpack_packet(packet, 8)
    assert len(packet) == 39 and header == (1, 0, 12, 2)
    np.testing.assert_array_equal(values, decoded)
    assert len(vehicles.pack_packet(0, 1, 12, 255, np.zeros(16))) == 71
    for invalid in (packet[:-1], packet + b"x"):
        with pytest.raises(ValueError):
            vehicles.unpack_packet(invalid, 8)
    with pytest.raises(ValueError):
        vehicles.pack_packet(1, 0, 12, 2, np.array([np.nan]))
    with pytest.raises(ValueError):
        vehicles.pack_packet(256, 0, 12, 2, values)


def test_structured_tracks_only_use_past_sightings_and_aligned_innovation() -> None:
    observations = np.zeros((1, 3, 16), dtype=np.float32)
    observations[0, 0, 7:10] = [0.1, 0, 1]
    observations[0, 2, 7:10] = [0.3, 0, 1]
    tracks = vehicles.causal_tracks(observations, 1)
    assert tracks[0, 1, 0, 0] == pytest.approx(0.1)
    assert tracks[0, 2, 0, 2] == pytest.approx(0.1)  # Two-second gap, not one tick.
    np.testing.assert_array_equal(
        tracks[:, :2], vehicles.causal_tracks(observations[:, :2], 1)
    )
    context = torch.zeros(1, 16)
    context[:, 4] = 0.2
    communicator = VehicleCommunicator("innovation", first_horizon_seconds=1)
    payload, selected = communicator.message(
        torch.zeros(1, 3, 16),
        context,
        torch.zeros(1, 16),
        torch.from_numpy(tracks[:, 2]),
    )
    assert selected[0, 0] == 1
    assert payload[0, 0] == pytest.approx(0.2)  # (.3 + .1*1) - receiver future .2


def test_empty_focused_subset_is_missing_not_zero() -> None:
    targets = np.zeros((1, 2, 3, 3, 2), dtype=np.float32)
    visible = np.ones((1, 2, 2, 3), dtype=bool)
    metrics = vehicles.prediction_metrics(
        targets, targets, visible, np.array(["receiver_visible"]), 20
    )
    assert metrics["complementary"]["ade_m"] is None
    result = {
        "seed": 0,
        "methods": {method: {"normal": metrics} for method in vehicles.METHODS},
    }
    summary = vehicles.summarize_replicates([result])
    assert summary["summary"]["complementary"]["b6_minus_b4_mean_m"] is None
    assert summary["summary"]["all"]["b6_minus_b4_mean_m"] == 0


def test_test_labels_cannot_change_training_or_checkpoint_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.set_num_threads(1)
    batch = collect_neighborhood_trajectories(episodes=16, horizon=5, seed=8)
    monkeypatch.setattr(
        vehicles, "collect_neighborhood_trajectories", lambda **kwargs: batch
    )
    first = vehicles.run_vehicle_seed(
        seed=2,
        output_dir=tmp_path / "first",
        episodes=16,
        horizon=5,
        world_epochs=2,
        communication_epochs=2,
    )
    changed_targets = batch.targets.copy()
    changed_targets[vehicles.episode_split(16)[2]] += 100
    changed = replace(batch, targets=changed_targets)
    monkeypatch.setattr(
        vehicles, "collect_neighborhood_trajectories", lambda **kwargs: changed
    )
    second = vehicles.run_vehicle_seed(
        seed=2,
        output_dir=tmp_path / "second",
        episodes=16,
        horizon=5,
        world_epochs=2,
        communication_epochs=2,
    )
    assert first["training"] == second["training"]
    assert first["methods"]["conditioned"]["wire"]["total_bytes_per_tick"] == 110
    assert (
        first["methods"]["conditioned"]["normal"]["all"]["ade_m"]
        != second["methods"]["conditioned"]["normal"]["all"]["ade_m"]
    )
    with (
        np.load(tmp_path / "first/seed-2-predictions.npz") as a,
        np.load(tmp_path / "second/seed-2-predictions.npz") as b,
    ):
        for field in a.files:
            np.testing.assert_array_equal(a[field], b[field])
        assert not np.array_equal(a["conditioned_states"], a["conditioned_zero_states"])


def test_visibility_subsets_do_not_collide_with_scenario_names() -> None:
    targets = np.zeros((1, 2, 3, 3, 2), dtype=np.float32)
    visible = np.zeros((1, 2, 2, 3), dtype=bool)
    visible[:, :, 0, 0] = True
    metrics = vehicles.prediction_metrics(
        targets, targets, visible, np.array(["receiver_visible"]), 20
    )
    assert metrics["receiver_visible"]["object_ticks"] == 2
    assert metrics["scenario:receiver_visible"]["object_ticks"] == 6
    assert (
        metrics["receiver_hidden"]["object_ticks"]
        + metrics["receiver_visible"]["object_ticks"]
        == metrics["all"]["object_ticks"]
    )
