import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from predictive_comm.ui.services import (
    WorkbenchPaths,
    build_tracking_step_trace,
    generate_trajectories,
    load_m2_metrics,
    load_m3_metrics,
    load_m4_metrics,
    load_m5_cost_metrics,
    load_m5_seed_replication_metrics,
    load_metrics,
    run_m2_structured_comparison,
    run_m3_baseline_suite,
    run_m4_learned_communication,
    run_m5_cost_audit,
    run_m5_seed_replication,
    run_simulator_smoke,
    train_m1,
)


def test_tracking_trace_exposes_one_complementary_transition() -> None:
    paths = WorkbenchPaths(Path(__file__).parents[1])
    with np.load(paths.m4_trajectory_path) as trajectories:
        trace = build_tracking_step_trace(
            observations=trajectories["observations"],
            ground_truth_state=trajectories["ground_truth_state"],
            visibility=trajectories["visibility"],
            dt=0.1,
        )

    assert trace.sender_visible is True
    assert trace.receiver_visible is False
    assert trace.sender_observation.shape == (7,)
    assert trace.receiver_observation.shape == (7,)
    assert trace.structured_message.shape == (4,)
    assert trace.no_communication_prediction.shape == (2,)
    assert trace.with_communication_prediction.shape == (2,)
    assert trace.with_communication_mae == 0.0
    assert trace.no_communication_mae > trace.with_communication_mae


def test_workbench_services_persist_reproducible_artifacts(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)
    trajectories = generate_trajectories(
        paths,
        episodes=4,
        horizon=5,
        seed=11,
    )

    summary = train_m1(
        paths,
        trajectories,
        seed=11,
        observation_dim=7,
        action_dim=2,
        embedding_dim=8,
        latent_dim=12,
        epochs=2,
        learning_rate=1e-2,
        validation_fraction=0.25,
    )

    assert paths.trajectory_path.exists()
    assert summary.checkpoint_path.exists()
    assert summary.rollout_plot_path.exists()
    metrics = load_metrics(paths)
    assert metrics is not None
    assert metrics["episodes"] == 4
    assert len(metrics["train_losses"]) == 2
    assert np.isfinite(summary.position_mae_last)


def test_workbench_runs_the_ci_simulator_smoke_command() -> None:
    paths = WorkbenchPaths(Path(__file__).parents[1])

    result = run_simulator_smoke(paths)

    assert result.succeeded
    assert "simulator smoke tests passed" in result.stdout


def test_workbench_persists_m2_comparison_artifacts(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)

    summary = run_m2_structured_comparison(
        paths,
        episodes=8,
        horizon=12,
        seed=2,
        sensor_range=0.6,
    )

    assert summary.trajectory_path.exists()
    assert summary.metrics_path.exists()
    assert summary.plot_path.exists()
    metrics = load_m2_metrics(paths)
    assert metrics is not None
    assert metrics["visibility"]["sender_only_steps"] > 0
    assert metrics["baselines"][1]["complementary_position_mae"] == 0.0


def test_workbench_persists_m3_baseline_suite_artifacts(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)

    summary = run_m3_baseline_suite(
        paths,
        episodes=32,
        horizon=16,
        seed=0,
        sensor_range=0.6,
        embedding_dim=8,
        latent_dim=8,
        world_model_epochs=2,
        fusion_epochs=10,
    )

    assert summary.trajectory_path.exists()
    assert summary.metrics_path.exists()
    assert summary.checkpoint_path.exists()
    assert summary.plot_path.exists()
    metrics = load_m3_metrics(paths)
    assert metrics is not None
    assert metrics["visibility"]["validation_sender_only_steps"] > 0
    assert metrics["equal_cost"]["matches"] is True
    assert metrics["baselines"][1]["message_bytes"] == 28


def test_workbench_persists_m4_learned_communication_artifacts(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)

    summary = run_m4_learned_communication(
        paths,
        episodes=32,
        horizon=16,
        seed=0,
        sensor_range=0.6,
        embedding_dim=8,
        latent_dim=8,
        world_model_epochs=2,
        fusion_epochs=10,
    )

    assert summary.trajectory_path.exists()
    assert summary.metrics_path.exists()
    assert summary.checkpoint_path.exists()
    assert summary.plot_path.exists()
    metrics = load_m4_metrics(paths)
    assert metrics is not None
    assert metrics["milestone"] == "M4"
    assert metrics["equal_cost"]["matches_b4"] is True
    b2 = next(item for item in metrics["baselines"] if item["name"].startswith("B2"))
    b5 = next(item for item in metrics["baselines"] if item["name"].startswith("B5"))
    b6 = next(item for item in metrics["baselines"] if item["name"].startswith("B6"))
    assert b5["message_bytes"] == 8
    assert b6["message_bytes"] == 28
    assert b5["complementary_position_mae"] == b2["complementary_position_mae"]
    assert all(
        np.isfinite(metrics["message_analysis"][condition]["position_mae"])
        for condition in ("normal_message", "zero_message", "shuffled_message")
    )


def test_workbench_persists_m5_cost_audit(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)
    paths.artifact_dir.mkdir(parents=True)
    paths.m4_metrics_path.write_text(
        json.dumps(
            {
                "git_commit": "abc123",
                "float_bytes": 4,
                "baselines": [
                    {
                        "name": "B0 no communication",
                        "bytes_per_evaluated_step": 0.0,
                        "messages_sent": 0,
                        "evaluated_steps": 2,
                        "total_bytes": 0,
                        "complementary_position_mae": 0.3,
                        "position_mae": 0.3,
                    },
                    {
                        "name": "B5 explicit innovation/residual",
                        "bytes_per_evaluated_step": 8.0,
                        "messages_sent": 2,
                        "evaluated_steps": 2,
                        "total_bytes": 16,
                        "complementary_position_mae": 0.1,
                        "position_mae": 0.1,
                    },
                    {
                        "name": "B6 receiver-conditioned learned message",
                        "bytes_per_evaluated_step": 28.0,
                        "messages_sent": 2,
                        "evaluated_steps": 2,
                        "total_bytes": 56,
                        "complementary_position_mae": 0.05,
                        "position_mae": 0.05,
                    },
                ],
            }
        )
    )

    audit = run_m5_cost_audit(paths)

    assert paths.m5_cost_metrics_path.exists()
    assert audit.row("B5 explicit innovation/residual").effective_bytes_per_step == 16
    metrics = load_m5_cost_metrics(paths)
    assert metrics is not None
    assert metrics["output_path"] == str(paths.m5_cost_metrics_path)


def test_workbench_persists_repeated_seed_replication(tmp_path) -> None:
    paths = WorkbenchPaths(tmp_path)
    m4_config = {
        "environment": {"sensor_range": 0.6, "dt": 0.1, "world_limit": 2.0},
        "data": {"episodes": 32, "horizon": 16},
        "model": {
            "observation_dim": 7,
            "action_dim": 2,
            "embedding_dim": 8,
            "latent_dim": 8,
        },
        "communication": {
            "sender_index": 0,
            "receiver_index": 1,
            "float_bytes": 4,
            "bottleneck_dim": 7,
            "message_dim": 7,
        },
        "training": {
            "world_model_epochs": 2,
            "world_model_learning_rate": 1e-3,
            "fusion_epochs": 5,
            "fusion_learning_rate": 3e-3,
            "complementary_weight": 8.0,
        },
        "validation_fraction": 0.25,
    }

    replication = run_m5_seed_replication(
        paths,
        seeds=[0, 1],
        m4_config=m4_config,
    )

    assert paths.m5_seed_replication_metrics_path.exists()
    assert paths.m5_seed_replication_plot_path.exists()
    assert replication.seeds == (0, 1)
    metrics = load_m5_seed_replication_metrics(paths)
    assert metrics is not None
    assert metrics["study"] == "repeated_seed_replication"
    assert metrics["output_path"] == str(paths.m5_seed_replication_metrics_path)


@pytest.mark.parametrize("quarto", [None, "/usr/local/bin/quarto"])
@pytest.mark.parametrize("returncode", [0, 1])
def test_book_build_preserves_command_and_failure_evidence(
    tmp_path, monkeypatch, quarto, returncode
) -> None:
    from predictive_comm.ui import services

    command = (
        [quarto, "render", "docs/book"]
        if quarto
        else ["uvx", "--from", "quarto-cli==1.10.18", "quarto", "render", "docs/book"]
    )
    monkeypatch.setattr(services.shutil, "which", lambda name: quarto)

    def run(actual_command, **kwargs):
        assert actual_command == command
        assert kwargs == {
            "cwd": tmp_path,
            "capture_output": True,
            "text": True,
            "timeout": 17,
            "check": False,
        }
        return subprocess.CompletedProcess(
            command, returncode, "render output", "detail"
        )

    monkeypatch.setattr(services.subprocess, "run", run)
    result = services.build_documentation(WorkbenchPaths(tmp_path), timeout=17)
    assert result.command == tuple(command)
    assert result.succeeded is (returncode == 0)
    assert result.returncode == returncode
    assert result.stdout == "render output"
    assert result.stderr == "detail"
