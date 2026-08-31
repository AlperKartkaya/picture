from pathlib import Path

import numpy as np

from predictive_comm.ui.services import (
    WorkbenchPaths,
    generate_trajectories,
    load_metrics,
    run_simulator_smoke,
    train_m1,
)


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
        encoder_dim=8,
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
