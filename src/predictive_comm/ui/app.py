"""Streamlit developer workbench for running and inspecting the project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from predictive_comm.data import TrajectoryBatch
from predictive_comm.ui.services import (
    WorkbenchPaths,
    build_documentation,
    generate_trajectories,
    load_m2_metrics,
    load_m3_metrics,
    load_m4_metrics,
    load_metrics,
    run_m2_structured_comparison,
    run_m3_baseline_suite,
    run_m4_learned_communication,
    run_simulator_smoke,
    train_m1,
)
from predictive_comm.visualization import tracking_scene_figure


def main() -> None:
    """Render the local workbench."""
    st.set_page_config(
        page_title="Predictive Communication Workbench",
        page_icon="🛰️",
        layout="wide",
    )
    paths = WorkbenchPaths(_repository_root())
    defaults = _load_defaults(paths.root)

    st.title("Predictive Communication Workbench")
    st.caption(
        "Run the current experiment pipeline, inspect predictions, and rebuild the "
        "living book without assembling terminal commands."
    )
    st.info(
        "M4 adds an explicit innovation baseline and a learned receiver-conditioned "
        "message at the M3 equal-cost point. M3 and M2 remain available as historical "
        "references."
    )

    m2_defaults = _load_config(
        paths.root / "configs" / "communication" / "m2_structured.yaml"
    )
    m3_defaults = _load_config(
        paths.root / "configs" / "communication" / "m3_baselines.yaml"
    )
    m4_defaults = _load_config(
        paths.root / "configs" / "communication" / "m4_receiver_conditioned.yaml"
    )
    tabs = st.tabs(
        ["Dashboard", "Simulation", "Data & model", "Communication", "Pipeline", "Docs"]
    )
    with tabs[0]:
        _render_dashboard(paths)
    with tabs[1]:
        _render_simulation(paths)
    with tabs[2]:
        _render_data_and_model(paths, defaults)
    with tabs[3]:
        _render_communication(paths, m4_defaults, m3_defaults, m2_defaults)
    with tabs[4]:
        _render_pipeline()
    with tabs[5]:
        _render_docs(paths)


def _render_dashboard(paths: WorkbenchPaths) -> None:
    st.subheader("Project status")
    if st.button("Run simulator smoke test"):
        with st.spinner("Checking the contract fixture and MPE2 adapter"):
            smoke = run_simulator_smoke(paths)
        if smoke.succeeded:
            st.success("Simulator smoke test passed.")
        else:
            st.error(f"Simulator smoke test failed with exit code {smoke.returncode}.")
        with st.expander("Smoke-test output"):
            st.code((smoke.stdout + "\n" + smoke.stderr).strip())
    columns = st.columns(4)
    columns[0].metric(
        "Trajectories", "ready" if paths.trajectory_path.exists() else "not generated"
    )
    columns[1].metric(
        "M1 metrics", "ready" if paths.metrics_path.exists() else "not trained"
    )
    columns[2].metric(
        "Rollout figure",
        "ready" if paths.rollout_plot_path.exists() else "not available",
    )
    columns[3].metric("Book outputs", "ready" if _docs_ready(paths) else "needs render")
    comparison_columns = st.columns(3)
    comparison_columns[0].metric(
        "M2 comparison",
        "ready" if paths.m2_metrics_path.exists() else "not evaluated",
    )
    comparison_columns[1].metric(
        "M3 suite",
        "ready" if paths.m3_metrics_path.exists() else "not evaluated",
    )
    comparison_columns[2].metric(
        "M4 learned message",
        "ready" if paths.m4_metrics_path.exists() else "not evaluated",
    )

    metrics = load_metrics(paths)
    if metrics is None:
        st.warning("Generate trajectories or train M1 from the Data & model tab.")
        return

    st.subheader("Latest M1 run")
    summary_columns = st.columns(4)
    summary_columns[0].metric(
        "Validation MSE", f"{metrics['validation_losses'][-1]:.6f}"
    )
    summary_columns[1].metric("Parameters", f"{metrics['parameter_count']:,}")
    summary_columns[2].metric("Rollout episode", str(metrics["rollout_episode"]))
    summary_columns[3].metric("Communication", metrics["communication"])
    st.caption(
        f"Seed {metrics['seed']} · {metrics['episodes']} episodes · "
        f"{metrics['horizon']} transitions · commit {metrics['git_commit']}"
    )
    st.line_chart(
        {
            "train MSE": metrics["train_losses"],
            "validation MSE": metrics["validation_losses"],
        }
    )
    if paths.rollout_plot_path.exists():
        st.image(
            str(paths.rollout_plot_path), caption="Held-out autoregressive rollout"
        )
    m2_metrics = load_m2_metrics(paths)
    if m2_metrics is not None:
        structured = next(
            baseline
            for baseline in m2_metrics["baselines"]
            if baseline["name"] == "B2 ideal structured state"
        )
        no_comm = next(
            baseline
            for baseline in m2_metrics["baselines"]
            if baseline["name"] == "B0 no communication"
        )
        st.subheader("Latest M2 comparison")
        m2_columns = st.columns(3)
        m2_columns[0].metric(
            "Sender-only steps", f"{m2_metrics['visibility']['sender_only_steps']:,}"
        )
        m2_columns[1].metric(
            "B0 complementary MAE", f"{no_comm['complementary_position_mae']:.4f}"
        )
        m2_columns[2].metric(
            "B2 complementary MAE", f"{structured['complementary_position_mae']:.4f}"
        )
        if paths.m2_plot_path.exists():
            st.image(str(paths.m2_plot_path), caption="M2 measured trade-off")
    m3_metrics = load_m3_metrics(paths)
    if m3_metrics is not None:
        st.subheader("Latest M3 baseline suite")
        m3_baselines = m3_metrics["baselines"]
        b0 = next(
            baseline
            for baseline in m3_baselines
            if baseline["name"] == "B0 no communication"
        )
        b4 = next(
            baseline
            for baseline in m3_baselines
            if baseline["name"] == "B4 fixed learned bottleneck"
        )
        m3_columns = st.columns(4)
        m3_columns[0].metric(
            "Validation sender-only steps",
            f"{m3_metrics['visibility']['validation_sender_only_steps']:,}",
        )
        m3_columns[1].metric(
            "B0 complementary MAE", f"{b0['complementary_position_mae']:.4f}"
        )
        m3_columns[2].metric(
            "B4 complementary MAE", f"{b4['complementary_position_mae']:.4f}"
        )
        m3_columns[3].metric(
            "Equal-cost payload",
            "yes" if m3_metrics.get("equal_cost", {}).get("matches") else "no",
        )
        if paths.m3_plot_path.exists():
            st.image(str(paths.m3_plot_path), caption="M3 measured trade-off")
    m4_metrics = load_m4_metrics(paths)
    if m4_metrics is not None:
        st.subheader("Latest M4 receiver-conditioned comparison")
        m4_baselines = m4_metrics["baselines"]
        b4 = next(
            baseline
            for baseline in m4_baselines
            if baseline["name"] == "B4 fixed learned bottleneck"
        )
        b6 = next(
            baseline
            for baseline in m4_baselines
            if baseline["name"] == "B6 receiver-conditioned learned message"
        )
        m4_columns = st.columns(4)
        m4_columns[0].metric(
            "B4 complementary MAE", f"{b4['complementary_position_mae']:.4f}"
        )
        m4_columns[1].metric(
            "B6 complementary MAE", f"{b6['complementary_position_mae']:.4f}"
        )
        m4_columns[2].metric(
            "B4/B6 equal-cost",
            "yes" if m4_metrics.get("equal_cost", {}).get("matches_b4") else "no",
        )
        m4_columns[3].metric("B6 payload", f"{b6['message_bytes']} bytes / step")
        if paths.m4_plot_path.exists():
            st.image(str(paths.m4_plot_path), caption="M4 measured trade-off")


def _render_simulation(paths: WorkbenchPaths) -> None:
    st.subheader("Trajectory viewer")
    trajectories = _load_trajectories(paths)
    if trajectories is None:
        st.warning("Generate trajectories from the Data & model tab first.")
        return
    episode = st.slider(
        "Episode",
        min_value=0,
        max_value=trajectories.num_episodes - 1,
        value=min(trajectories.num_episodes - 1, 0),
    )
    figure = tracking_scene_figure(
        trajectories.observations[episode],
        trajectories.ground_truth_state[episode],
    )
    st.pyplot(figure, clear_figure=True)
    st.caption(
        "The target path uses diagnostic ground truth; agent paths use only the "
        "recorded local observation positions. Visibility is not inferred from "
        "the plot."
    )


def _render_data_and_model(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    st.subheader("Run controls")
    data_defaults = defaults.get("data", {})
    model_defaults = defaults.get("model", {})
    training_defaults = defaults.get("training", {})
    left, right = st.columns(2)
    with left:
        episodes = st.number_input(
            "Episodes",
            min_value=2,
            max_value=10_000,
            value=int(data_defaults.get("episodes", 16)),
        )
        horizon = st.number_input(
            "Transitions per episode",
            min_value=1,
            max_value=10_000,
            value=int(data_defaults.get("horizon", 32)),
        )
        seed = st.number_input(
            "Seed", min_value=0, value=int(data_defaults.get("seed", 0))
        )
        if st.button("Generate trajectories", type="primary"):
            with st.spinner("Collecting deterministic trajectories"):
                trajectories = generate_trajectories(
                    paths,
                    episodes=int(episodes),
                    horizon=int(horizon),
                    seed=int(seed),
                )
            st.success(
                f"Saved {trajectories.num_episodes} episodes × {trajectories.horizon} "
                f"steps to `{paths.trajectory_path}`."
            )
    with right:
        encoder_dim = st.number_input(
            "Encoder width",
            min_value=1,
            max_value=512,
            value=int(model_defaults.get("encoder_dim", 32)),
        )
        latent_dim = st.number_input(
            "GRU latent width",
            min_value=1,
            max_value=1_024,
            value=int(model_defaults.get("latent_dim", 64)),
        )
        epochs = st.number_input(
            "Training epochs",
            min_value=1,
            max_value=10_000,
            value=int(training_defaults.get("epochs", 20)),
        )
        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.000001,
            max_value=1.0,
            value=float(training_defaults.get("learning_rate", 0.001)),
            format="%.6f",
        )
        if st.button("Train M1 GRU", type="primary"):
            trajectories = _load_trajectories(paths)
            if trajectories is None:
                with st.spinner("No dataset found; collecting it first"):
                    trajectories = generate_trajectories(
                        paths,
                        episodes=int(episodes),
                        horizon=int(horizon),
                        seed=int(seed),
                    )
            with st.spinner("Training on CPU"):
                summary = train_m1(
                    paths,
                    trajectories,
                    seed=int(seed),
                    observation_dim=int(model_defaults.get("observation_dim", 7)),
                    action_dim=int(model_defaults.get("action_dim", 2)),
                    encoder_dim=int(encoder_dim),
                    latent_dim=int(latent_dim),
                    epochs=int(epochs),
                    learning_rate=float(learning_rate),
                    validation_fraction=float(
                        defaults.get("validation_fraction", 0.25)
                    ),
                )
            st.success(
                f"Training complete: validation MSE "
                f"{summary.result.validation_losses[-1]:.6f}."
            )

    st.caption(
        "These controls call project-owned Python services rather than asking you "
        "to copy a shell command. Generated artifacts remain reproducible files."
    )


def _render_communication(
    paths: WorkbenchPaths,
    m4_defaults: dict[str, Any],
    m3_defaults: dict[str, Any],
    m2_defaults: dict[str, Any],
) -> None:
    """Render M4 controls first, retaining M3/M2 as inspectable history."""
    _render_m4_controls(paths, m4_defaults)
    with st.expander("Historical M3 baseline suite"):
        _render_m3_controls(paths, m3_defaults)
    with st.expander("Historical M2 oracle comparison"):
        _render_m2_controls(paths, m2_defaults)


def _render_m4_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the current M4 learned-message controls and evidence."""
    st.subheader("M4: receiver-conditioned communication")
    st.write(
        "Compare M3's frozen-world-model baselines with an explicit innovation "
        "message (B5) and a learned receiver-conditioned message (B6). The default "
        "B6 payload is seven float32 values, the same 28 bytes as B4."
    )
    st.caption(
        "B6 conditions the sender projection on the receiver's current context and "
        "trains the communicator plus receiver head while the local GRU stays frozen. "
        "The receiver context is simulator-side zero-cost side information in this "
        "controlled milestone; it is not a complete network accounting."
    )
    data_defaults = defaults.get("data", {})
    environment_defaults = defaults.get("environment", {})
    communication_defaults = defaults.get("communication", {})
    model_defaults = defaults.get("model", {})
    training_defaults = defaults.get("training", {})
    with st.form("m4-comparison-form", border=True):
        left, right = st.columns(2)
        with left:
            episodes = st.number_input(
                "Episodes",
                min_value=4,
                max_value=10_000,
                value=int(data_defaults.get("episodes", 128)),
                key="m4_episodes",
            )
            horizon = st.number_input(
                "Transitions per episode",
                min_value=1,
                max_value=10_000,
                value=int(data_defaults.get("horizon", 32)),
                key="m4_horizon",
            )
            seed = st.number_input(
                "Seed", min_value=0, value=int(defaults.get("seed", 0)), key="m4_seed"
            )
            sensor_range = st.number_input(
                "Sensor range",
                min_value=0.05,
                max_value=3.0,
                value=float(environment_defaults.get("sensor_range", 0.6)),
                step=0.05,
                format="%.2f",
                key="m4_sensor_range",
            )
        with right:
            latent_dim = st.number_input(
                "GRU latent width",
                min_value=1,
                max_value=1_024,
                value=int(model_defaults.get("latent_dim", 64)),
                key="m4_latent_dim",
            )
            bottleneck_dim = st.number_input(
                "M3 bottleneck floats",
                min_value=1,
                max_value=1_024,
                value=int(communication_defaults.get("bottleneck_dim", 7)),
                key="m4_bottleneck_dim",
            )
            message_dim = st.number_input(
                "B6 message floats",
                min_value=1,
                max_value=1_024,
                value=int(communication_defaults.get("message_dim", 7)),
                key="m4_message_dim",
            )
            world_model_epochs = st.number_input(
                "World-model epochs",
                min_value=1,
                max_value=10_000,
                value=int(training_defaults.get("world_model_epochs", 20)),
                key="m4_world_model_epochs",
            )
            fusion_epochs = st.number_input(
                "Communication epochs",
                min_value=1,
                max_value=10_000,
                value=int(training_defaults.get("fusion_epochs", 250)),
                key="m4_fusion_epochs",
            )
        submitted = st.form_submit_button(
            "Run M4 learned communication", type="primary"
        )
    if submitted:
        with st.spinner(
            "Training the frozen-GRU receiver-conditioned comparison on CPU"
        ):
            summary = run_m4_learned_communication(
                paths,
                episodes=int(episodes),
                horizon=int(horizon),
                seed=int(seed),
                sensor_range=float(sensor_range),
                sender_index=int(communication_defaults.get("sender_index", 0)),
                receiver_index=int(communication_defaults.get("receiver_index", 1)),
                dt=float(environment_defaults.get("dt", 0.1)),
                world_limit=float(environment_defaults.get("world_limit", 2.0)),
                float_bytes=int(communication_defaults.get("float_bytes", 4)),
                bottleneck_dim=int(bottleneck_dim),
                message_dim=int(message_dim),
                observation_dim=int(model_defaults.get("observation_dim", 7)),
                action_dim=int(model_defaults.get("action_dim", 2)),
                encoder_dim=int(model_defaults.get("encoder_dim", 32)),
                latent_dim=int(latent_dim),
                world_model_epochs=int(world_model_epochs),
                world_model_learning_rate=float(
                    training_defaults.get("world_model_learning_rate", 1e-3)
                ),
                fusion_epochs=int(fusion_epochs),
                fusion_learning_rate=float(
                    training_defaults.get("fusion_learning_rate", 3e-3)
                ),
                complementary_weight=float(
                    training_defaults.get("complementary_weight", 8.0)
                ),
                validation_fraction=float(defaults.get("validation_fraction", 0.25)),
            )
        st.success(
            f"Saved M4 metrics, checkpoint, and trade-off figure to `"
            f"{summary.metrics_path.parent}`."
        )

    metrics = load_m4_metrics(paths)
    if metrics is None:
        st.warning("Run M4 to create learned-message evidence artifacts.")
    else:
        st.caption(
            f"Metrics: `{paths.m4_metrics_path}` · trajectory: "
            f"`{paths.m4_trajectory_path}` · "
            f"checkpoint: `{paths.m4_checkpoint_path}` · "
            f"plot: `{paths.m4_plot_path}`"
        )
        _render_baseline_table(metrics, paths.m4_plot_path, "M4")
        analysis = metrics.get("message_analysis", {})
        if analysis:
            st.subheader("B6 message ablations")
            st.dataframe(
                [
                    {
                        "condition": label.replace("_", " "),
                        "all-step MAE": values["position_mae"],
                        "sender-only MAE": values["complementary_position_mae"],
                    }
                    for label, values in analysis.items()
                    if isinstance(values, dict) and "position_mae" in values
                ],
                hide_index=True,
            )
            st.caption(
                "The zero and shuffled rows are diagnostic interventions, not extra "
                "communication baselines; they retain B6's measured payload cost."
            )


def _render_m3_controls(
    paths: WorkbenchPaths,
    defaults: dict[str, Any],
) -> None:
    """Render the retained M3 baseline suite controls and evidence."""
    st.subheader("M3: communication baseline suite")
    st.write(
        "Compare five explicit baselines on held-out sender-visible / receiver-blind "
        "steps: no communication, raw observations, a sender-local structured track, "
        "the full frozen GRU representation, and a fixed learned bottleneck."
    )
    st.caption(
        "B1 and B2 are causal sender-local messages. B3 and B4 freeze the local GRU "
        "before training receiver fusion heads; B4 defaults to the same 28-byte cost "
        "as B1. Ground truth is an offline training/evaluation target, not a message."
    )
    data_defaults = defaults.get("data", {})
    environment_defaults = defaults.get("environment", {})
    communication_defaults = defaults.get("communication", {})
    model_defaults = defaults.get("model", {})
    training_defaults = defaults.get("training", {})
    with st.form("m3-comparison-form", border=True):
        left, right = st.columns(2)
        with left:
            episodes = st.number_input(
                "Episodes",
                min_value=4,
                max_value=10_000,
                value=int(data_defaults.get("episodes", 128)),
                key="m3_episodes",
            )
            horizon = st.number_input(
                "Transitions per episode",
                min_value=1,
                max_value=10_000,
                value=int(data_defaults.get("horizon", 32)),
                key="m3_horizon",
            )
            seed = st.number_input(
                "Seed", min_value=0, value=int(defaults.get("seed", 0)), key="m3_seed"
            )
            sensor_range = st.number_input(
                "Sensor range",
                min_value=0.05,
                max_value=3.0,
                value=float(environment_defaults.get("sensor_range", 0.6)),
                step=0.05,
                format="%.2f",
                key="m3_sensor_range",
            )
        with right:
            latent_dim = st.number_input(
                "GRU latent width",
                min_value=1,
                max_value=1_024,
                value=int(model_defaults.get("latent_dim", 64)),
                key="m3_latent_dim",
            )
            bottleneck_dim = st.number_input(
                "Fixed bottleneck floats",
                min_value=1,
                max_value=1_024,
                value=int(communication_defaults.get("bottleneck_dim", 7)),
                key="m3_bottleneck_dim",
            )
            world_model_epochs = st.number_input(
                "World-model epochs",
                min_value=1,
                max_value=10_000,
                value=int(training_defaults.get("world_model_epochs", 20)),
                key="m3_world_model_epochs",
            )
            fusion_epochs = st.number_input(
                "Fusion-head epochs",
                min_value=1,
                max_value=10_000,
                value=int(training_defaults.get("fusion_epochs", 250)),
                key="m3_fusion_epochs",
            )
        submitted = st.form_submit_button("Run M3 baseline suite", type="primary")
    if submitted:
        with st.spinner("Training the frozen-GRU comparison on CPU"):
            summary = run_m3_baseline_suite(
                paths,
                episodes=int(episodes),
                horizon=int(horizon),
                seed=int(seed),
                sensor_range=float(sensor_range),
                sender_index=int(communication_defaults.get("sender_index", 0)),
                receiver_index=int(communication_defaults.get("receiver_index", 1)),
                dt=float(environment_defaults.get("dt", 0.1)),
                world_limit=float(environment_defaults.get("world_limit", 2.0)),
                float_bytes=int(communication_defaults.get("float_bytes", 4)),
                bottleneck_dim=int(bottleneck_dim),
                observation_dim=int(model_defaults.get("observation_dim", 7)),
                action_dim=int(model_defaults.get("action_dim", 2)),
                encoder_dim=int(model_defaults.get("encoder_dim", 32)),
                latent_dim=int(latent_dim),
                world_model_epochs=int(world_model_epochs),
                world_model_learning_rate=float(
                    training_defaults.get("world_model_learning_rate", 1e-3)
                ),
                fusion_epochs=int(fusion_epochs),
                fusion_learning_rate=float(
                    training_defaults.get("fusion_learning_rate", 3e-3)
                ),
                complementary_weight=float(
                    training_defaults.get("complementary_weight", 8.0)
                ),
                validation_fraction=float(defaults.get("validation_fraction", 0.25)),
            )
        st.success(
            f"Saved M3 metrics, checkpoint, and trade-off figure to `"
            f"{summary.metrics_path.parent}`."
        )

    metrics = load_m3_metrics(paths)
    if metrics is None:
        st.warning("Run the suite to create M3 evidence artifacts.")
    else:
        st.caption(
            f"Metrics: `{paths.m3_metrics_path}` · trajectory: "
            f"`{paths.m3_trajectory_path}` · "
            f"checkpoint: `{paths.m3_checkpoint_path}` · "
            f"plot: `{paths.m3_plot_path}`"
        )
        _render_baseline_table(metrics, paths.m3_plot_path, "M3")


def _render_m2_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the retained M2 oracle controls and evidence."""
    st.write(
        "M2's ideal structured track remains useful as a deliberately labeled "
        "upper bound. It reads diagnostic ground truth and is not deployable."
    )
    data_defaults = defaults.get("data", {})
    environment_defaults = defaults.get("environment", {})
    communication_defaults = defaults.get("communication", {})
    with st.form("m2-comparison-form", border=True):
        episodes = st.number_input(
            "Episodes",
            min_value=2,
            max_value=10_000,
            value=int(data_defaults.get("episodes", 128)),
            key="m2_episodes",
        )
        horizon = st.number_input(
            "Transitions per episode",
            min_value=1,
            max_value=10_000,
            value=int(data_defaults.get("horizon", 32)),
            key="m2_horizon",
        )
        seed = st.number_input(
            "Seed", min_value=0, value=int(defaults.get("seed", 0)), key="m2_seed"
        )
        sensor_range = st.number_input(
            "Sensor range",
            min_value=0.05,
            max_value=3.0,
            value=float(environment_defaults.get("sensor_range", 0.6)),
            step=0.05,
            format="%.2f",
            key="m2_sensor_range",
        )
        submitted = st.form_submit_button("Run M2 comparison")
    if submitted:
        with st.spinner("Collecting complementary visibility trajectories"):
            summary = run_m2_structured_comparison(
                paths,
                episodes=int(episodes),
                horizon=int(horizon),
                seed=int(seed),
                sensor_range=float(sensor_range),
                sender_index=int(communication_defaults.get("sender_index", 0)),
                receiver_index=int(communication_defaults.get("receiver_index", 1)),
                dt=float(environment_defaults.get("dt", 0.1)),
                world_limit=float(environment_defaults.get("world_limit", 2.0)),
                float_bytes=int(communication_defaults.get("float_bytes", 4)),
            )
        st.success(
            f"Saved M2 metrics and trade-off figure to `{summary.metrics_path.parent}`."
        )
    metrics = load_m2_metrics(paths)
    if metrics is None:
        st.warning("Run the M2 comparison to create its evidence artifacts.")
        return
    _render_baseline_table(metrics, paths.m2_plot_path, "M2")


def _render_baseline_table(
    metrics: dict[str, Any], plot_path: Path, milestone: str
) -> None:
    """Render a compact baseline table and the corresponding figure."""
    st.dataframe(
        [
            {
                "baseline": baseline["name"],
                "bytes / step": baseline["bytes_per_evaluated_step"],
                "total bytes": baseline["total_bytes"],
                "all-step MAE": baseline["position_mae"],
                "sender-only MAE": baseline["complementary_position_mae"],
                "sender-only steps": baseline["complementary_steps"],
            }
            for baseline in metrics["baselines"]
        ],
        hide_index=True,
    )
    visibility = metrics["visibility"]
    if milestone in {"M3", "M4"}:
        st.caption(
            f"Validation sender-visible steps: "
            f"{visibility['validation_sender_visible_steps']:,} · "
            f"receiver-blind steps: "
            f"{visibility['validation_receiver_blind_steps']:,} · "
            f"sender-only steps: {visibility['validation_sender_only_steps']:,}"
        )
        equal_cost = metrics.get("equal_cost", {})
        st.caption(
            f"B1/B4 equal-cost comparison: "
            f"{equal_cost.get('raw_observation_bytes', '?')} vs "
            f"{equal_cost.get('fixed_bottleneck_bytes', '?')} bytes · "
            f"match={equal_cost.get('matches', False)}"
        )
        if milestone == "M4":
            st.caption(
                f"B4/B6 equal-cost comparison: "
                f"{equal_cost.get('fixed_bottleneck_bytes', '?')} vs "
                f"{equal_cost.get('receiver_conditioned_message_bytes', '?')} bytes · "
                f"match={equal_cost.get('matches_b4', False)}"
            )
    else:
        st.caption(
            f"Sender-visible steps: {visibility['sender_visible_steps']:,} · "
            f"receiver-blind steps: {visibility['receiver_blind_steps']:,} · "
            f"sender-only steps: {visibility['sender_only_steps']:,}"
        )
    if plot_path.exists():
        st.image(str(plot_path), caption=f"{milestone} prediction quality vs payload")
    st.info(metrics.get("baseline_caveat", ""))


def _render_pipeline() -> None:
    st.subheader("Current pipeline")
    st.graphviz_chart(
        """
        digraph pipeline {
          rankdir=LR;
          node [shape=box, style=rounded];
          world [label="contract fixture\n+ MPE2 adapter"];
          data [label="scripted trajectories\n[E,T,A,F]"];
          model [label="MLP + per-agent GRU"];
          rollout [label="next-observation\nrollout + plot"];
          communication [label="M2 oracle\nreference"];
          baselines [label="M3 B0–B4\nbaseline suite"];
          learned [label="M4 B5/B6\nreceiver-conditioned"];
          future [label="M5 measured\nresource constraint", style="rounded,dashed"];
          world -> data -> model -> rollout -> communication -> baselines;
          baselines -> learned -> future;
        }
        """,
        width="stretch",
    )
    st.markdown(
        "M1 predicts locally. M2 established that sender-only visibility can help. "
        "M3 measured sender-local baselines; M4 adds an explicit innovation and a "
        "learned receiver-conditioned message before resource-aware gating."
    )


def _render_docs(paths: WorkbenchPaths) -> None:
    st.subheader("Living book outputs")
    st.write(
        "The HTML directory and PDF are checked-in build outputs. Use this button "
        "after changing `.qmd` or related documentation, then verify the paths below."
    )
    if st.button("Freshly render HTML + PDF", type="primary"):
        with st.spinner("Rendering the Quarto book"):
            build = build_documentation(paths)
        if build.succeeded:
            st.success("Documentation rendered successfully.")
        else:
            st.error(f"Documentation render failed with exit code {build.returncode}.")
        with st.expander("Quarto output"):
            st.code((build.stdout + "\n" + build.stderr).strip()[-12_000:])

    st.code(str(paths.docs_html_path), language="text")
    st.code(str(paths.docs_pdf_path), language="text")
    if paths.docs_pdf_path.exists():
        st.download_button(
            "Download PDF",
            data=paths.docs_pdf_path.read_bytes(),
            file_name=paths.docs_pdf_path.name,
            mime="application/pdf",
        )
    if paths.docs_html_path.exists():
        st.download_button(
            "Download HTML entry point",
            data=paths.docs_html_path.read_bytes(),
            file_name=paths.docs_html_path.name,
            mime="text/html",
        )
        with st.expander("HTML preview"):
            st.html(paths.docs_html_path.read_text())
    else:
        st.warning("No HTML output exists yet. Render the book first.")


def _load_trajectories(paths: WorkbenchPaths) -> TrajectoryBatch | None:
    if not paths.trajectory_path.exists():
        return None
    try:
        return TrajectoryBatch.load(paths.trajectory_path)
    except (OSError, KeyError, ValueError, TypeError) as error:
        st.error(f"Could not load trajectory artifact: {error}")
        return None


def _load_defaults(root: Path) -> dict[str, Any]:
    return _load_config(root / "configs" / "world_model" / "gru.yaml")


def _load_config(config_path: Path) -> dict[str, Any]:
    try:
        return yaml.safe_load(config_path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _docs_ready(paths: WorkbenchPaths) -> bool:
    return paths.docs_html_path.is_file() and paths.docs_pdf_path.is_file()


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


if __name__ == "__main__":
    main()
