"""Streamlit developer workbench for running and understanding the project."""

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
from predictive_comm.visualization import tracking_scene_figure

NAVIGATION = ["Overview", "Run pipeline", "Inspect evidence", "Read the book"]


def main() -> None:
    """Render the local workbench."""
    st.set_page_config(
        page_title="Predictive Communication Workbench",
        page_icon=":material/hub:",
        layout="wide",
    )
    paths = WorkbenchPaths(_repository_root())
    defaults = _load_defaults(paths.root)
    m2_defaults = _load_config(
        paths.root / "configs" / "communication" / "m2_structured.yaml"
    )
    m3_defaults = _load_config(
        paths.root / "configs" / "communication" / "m3_baselines.yaml"
    )
    m4_defaults = _load_config(
        paths.root / "configs" / "communication" / "m4_receiver_conditioned.yaml"
    )
    m5_defaults = _load_config(
        paths.root / "configs" / "communication" / "m5_cost_audit.yaml"
    )
    m5_replication_defaults = _load_config(
        paths.root / "configs" / "communication" / "m5_seed_replication.yaml"
    )

    with st.sidebar:
        st.header("Workbench")
        view = st.radio("Choose a view", NAVIGATION, key="workbench_view")
        st.caption("Current milestone: M5 · cost audit + seed replication")
        st.caption(
            "Artifacts are local files; the UI does not create a second data store."
        )
        st.code(str(paths.artifact_dir), language="text")

    st.title("Predictive Communication Workbench")
    st.caption(
        "A local control surface for the same reproducible services, configs, and "
        "artifacts used by the command line."
    )

    if view == "Overview":
        _render_overview(paths)
    elif view == "Run pipeline":
        _render_run_pipeline(
            paths,
            defaults,
            m2_defaults,
            m3_defaults,
            m4_defaults,
            m5_defaults,
            m5_replication_defaults,
        )
    elif view == "Inspect evidence":
        _render_evidence(paths)
    else:
        _render_book(paths)


def _render_overview(paths: WorkbenchPaths) -> None:
    """Explain the active question and give the shortest route through the app."""
    st.subheader("Current research question")
    st.markdown(
        "**Given two agents with partial observations and local predictive models, "
        "which message helps the receiver predict the next target position with the "
        "least measured payload cost?**"
    )
    st.caption(
        "The current fixture is a small vector-observation tracking task. It is a "
        "learning and evaluation instrument, not a physical or live autonomy system."
    )

    with st.container(border=True):
        st.subheader("What the current M4 run does")
        st.markdown(
            "1. Generates deterministic trajectories from the tracking fixture.\n"
            "2. Trains a small local GRU predictor on the first 75% of episodes.\n"
            "3. Freezes that GRU and compares B0–B6 messages on the final 25%.\n"
            "4. Reports prediction error and measured `float32` payload bytes together."
        )
        st.info(
            "The focused evaluation is the **sender-visible and receiver-blind** "
            "subset: steps where the sender can see the target while the receiver "
            "cannot. This isolates information that communication could provide.",
            icon=":material/info:",
        )

    st.subheader("Project status")
    with st.container(horizontal=True):
        st.metric(
            "Trajectories",
            "ready" if paths.trajectory_path.exists() else "not generated",
            border=True,
        )
        st.metric(
            "M4 evidence",
            "ready" if paths.m4_metrics_path.exists() else "not evaluated",
            border=True,
        )
        st.metric(
            "M5 cost audit",
            "ready" if paths.m5_cost_metrics_path.exists() else "not audited",
            border=True,
        )
        st.metric(
            "Book outputs",
            "ready" if _docs_ready(paths) else "needs render",
            border=True,
        )

    st.subheader("Use the workbench in this order")
    st.markdown(
        "- **Run pipeline:** create data, train the local predictor, run M4, or "
        "audit receiver-context cost in M5.\n"
        "- **Inspect evidence:** see exactly what was evaluated, how the split and "
        "metrics work, and where each artifact lives.\n"
        "- **Read the book:** render the source into the tracked HTML and PDF outputs."
    )
    with st.container(border=True):
        st.subheader("Evidence boundary")
        st.write(
            "A successful button click proves only that the local service completed. "
            "The current results do not establish generalization across seeds, a "
            "real wireless link, hardware-in-the-loop behavior, physical tracking "
            "accuracy, or live autonomy."
        )
        if st.button("Run simulator smoke test", icon=":material/play_arrow:"):
            _run_smoke(paths)

    m4_metrics = load_m4_metrics(paths)
    if m4_metrics is not None:
        st.subheader("Latest M4 evidence at a glance")
        b4 = next(
            item
            for item in m4_metrics["baselines"]
            if item["name"] == "B4 fixed learned bottleneck"
        )
        b6 = next(
            item
            for item in m4_metrics["baselines"]
            if item["name"] == "B6 receiver-conditioned learned message"
        )
        with st.container(horizontal=True):
            st.metric(
                "B4 focused MAE",
                f"{b4['complementary_position_mae']:.4f}",
                help=(
                    "Mean absolute error on held-out sender-visible/receiver-blind "
                    "steps."
                ),
                border=True,
            )
            st.metric(
                "B6 focused MAE",
                f"{b6['complementary_position_mae']:.4f}",
                help=(
                    "Mean absolute error on held-out sender-visible/receiver-blind "
                    "steps."
                ),
                border=True,
            )
            st.metric(
                "B4/B6 payload",
                f"{b4['message_bytes']} bytes",
                help=(
                    "Measured payload per evaluated transition; float32 values cost "
                    "four bytes each."
                ),
                border=True,
            )
        st.caption(
            f"Source: `{m4_metrics['config']}` · seed {m4_metrics['seed']} · "
            f"{m4_metrics['episodes']} episodes × "
            f"{m4_metrics['horizon']} transitions · "
            f"metrics: `{paths.m4_metrics_path}`"
        )

    m5_metrics = load_m5_cost_metrics(paths)
    if m5_metrics is not None:
        st.subheader("Latest M5 cost audit at a glance")
        b5 = next(
            item
            for item in m5_metrics["rows"]
            if item["name"] == "B5 explicit innovation/residual"
        )
        b6 = next(
            item
            for item in m5_metrics["rows"]
            if item["name"] == "B6 receiver-conditioned learned message"
        )
        with st.container(horizontal=True):
            st.metric(
                "B5 effective bytes/step",
                f"{b5['effective_bytes_per_step']:.1f}",
                help=(
                    "M4 payload plus expected receiver-context bytes at the "
                    "audited frequency."
                ),
                border=True,
            )
            st.metric(
                "B6 effective bytes/step",
                f"{b6['effective_bytes_per_step']:.1f}",
                help=(
                    "M4 payload plus expected receiver-context bytes at the "
                    "audited frequency."
                ),
                border=True,
            )
            st.metric(
                "Context refresh frequency",
                f"{m5_metrics['context_refresh_frequency']:.2f}",
                help=(
                    "Expected fresh context exchange per evaluated step; not a "
                    "packet trace."
                ),
                border=True,
            )
        st.caption(
            "Source M4 metrics: "
            + str(m5_metrics["source_metrics_path"])
            + " · audit: "
            + str(paths.m5_cost_metrics_path)
        )

    replication = load_m5_seed_replication_metrics(paths)
    if replication is not None:
        st.subheader("Latest repeated-seed check")
        paired = replication["paired_b4_b6"]
        difference = paired["difference"]
        with st.container(horizontal=True):
            st.metric(
                "Seeds evaluated",
                str(replication["seed_count"]),
                border=True,
            )
            st.metric(
                "B6 minus B4 focused MAE",
                f"{difference['mean']:+.4f}",
                help="Negative means B6 had lower focused error on average.",
                border=True,
            )
            st.metric(
                "B6 lower-error seeds",
                f"{paired['b6_lower_error_count']}/{replication['seed_count']}",
                border=True,
            )
        st.caption(
            "Descriptive paired result; source config: "
            + str(replication["source_config"])
            + " · artifact: "
            + str(paths.m5_seed_replication_metrics_path)
        )


def _render_run_pipeline(
    paths: WorkbenchPaths,
    defaults: dict[str, Any],
    m2_defaults: dict[str, Any],
    m3_defaults: dict[str, Any],
    m4_defaults: dict[str, Any],
    m5_defaults: dict[str, Any],
    m5_replication_defaults: dict[str, Any],
) -> None:
    """Render one ordered execution path with historical controls kept secondary."""
    st.subheader("Run pipeline")
    st.write(
        "The first two stages are the general M1 data/model path. M4 is a separate, "
        "self-contained comparison service: it generates its own M4 trajectory file "
        "and trains its own frozen local GRU so the result is reproducible from one "
        "config. It does not silently reuse the M1 checkpoint."
    )
    _render_data_and_model(paths, defaults)
    _render_m4_controls(paths, m4_defaults)
    _render_m5_controls(paths, m5_defaults)
    _render_m5_replication_controls(paths, m5_replication_defaults, m4_defaults)
    with st.expander("Historical controls: M3 baseline suite"):
        _render_m3_controls(paths, m3_defaults)
    with st.expander("Historical controls: M2 ideal structured-state upper bound"):
        _render_m2_controls(paths, m2_defaults)


def _render_data_and_model(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the general trajectory and local predictor stages."""
    data_defaults = defaults.get("data", {})
    model_defaults = defaults.get("model", {})
    training_defaults = defaults.get("training", {})

    with st.container(border=True):
        st.subheader("Stage 1 · generate trajectories")
        st.write(
            "Creates scripted trajectories from the deterministic tracking fixture. "
            "Each sample stores observations, actions, next observations, diagnostic "
            "ground truth, and visibility flags."
        )
        with st.form("trajectory-form", border=True):
            episodes = st.number_input(
                "Episodes",
                min_value=2,
                max_value=10_000,
                value=int(data_defaults.get("episodes", 16)),
                key="data_episodes",
            )
            horizon = st.number_input(
                "Transitions per episode",
                min_value=1,
                max_value=10_000,
                value=int(data_defaults.get("horizon", 32)),
                key="data_horizon",
            )
            seed = st.number_input(
                "Seed",
                min_value=0,
                value=int(data_defaults.get("seed", 0)),
                key="data_seed",
            )
            submitted = st.form_submit_button(
                "Generate trajectories", type="primary", icon=":material/database:"
            )
        st.caption(f"Output: `{paths.trajectory_path}`")
        if submitted:
            try:
                with st.spinner("Collecting deterministic trajectories"):
                    trajectories = generate_trajectories(
                        paths,
                        episodes=int(episodes),
                        horizon=int(horizon),
                        seed=int(seed),
                    )
                st.success(
                    f"Saved {trajectories.num_episodes} episodes × "
                    f"{trajectories.horizon} "
                    f"steps to `{paths.trajectory_path}`."
                )
            # UI boundary: preserve the service error visibly.
            except Exception as error:
                st.error("Trajectory generation failed.")
                st.exception(error)

    with st.container(border=True):
        st.subheader("Stage 2 · train the local predictor")
        st.write(
            "Trains the small MLP-plus-GRU world-model baseline to predict the next "
            "local observation. The first 75% of episodes train it; the remaining "
            "episodes are held out for validation. No communication is used."
        )
        with st.form("world-model-form", border=True):
            encoder_dim = st.number_input(
                "Encoder width",
                min_value=1,
                max_value=512,
                value=int(model_defaults.get("encoder_dim", 32)),
                key="model_encoder_dim",
            )
            latent_dim = st.number_input(
                "GRU latent width",
                min_value=1,
                max_value=1_024,
                value=int(model_defaults.get("latent_dim", 64)),
                key="model_latent_dim",
            )
            epochs = st.number_input(
                "Training epochs",
                min_value=1,
                max_value=10_000,
                value=int(training_defaults.get("epochs", 20)),
                key="model_epochs",
            )
            learning_rate = st.number_input(
                "Learning rate",
                min_value=0.000001,
                max_value=1.0,
                value=float(training_defaults.get("learning_rate", 0.001)),
                format="%.6f",
                key="model_learning_rate",
            )
            trajectories_available = paths.trajectory_path.exists()
            submitted = st.form_submit_button(
                "Train M1 GRU",
                type="primary",
                icon=":material/model_training:",
                disabled=not trajectories_available,
            )
        st.caption(
            f"Input: `{paths.trajectory_path}` · outputs: `{paths.checkpoint_path}`, "
            f"`{paths.metrics_path}`, `{paths.rollout_plot_path}`"
        )
        if not trajectories_available:
            st.caption("Generate trajectories in Stage 1 to enable this action.")
        if submitted:
            trajectories = _load_trajectories(paths)
            if trajectories is None:
                st.error(
                    "The trajectory artifact disappeared before training could start."
                )
                return
            try:
                with st.spinner("Training the local predictor on CPU"):
                    summary = train_m1(
                        paths,
                        trajectories,
                        seed=int(data_defaults.get("seed", 0)),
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
                    f"Training complete: held-out next-observation MSE "
                    f"{summary.result.validation_losses[-1]:.6f}."
                )
            # UI boundary: preserve the service error visibly.
            except Exception as error:
                st.error("World-model training failed.")
                st.exception(error)


def _render_m4_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the current M4 action with its full evaluation contract."""
    with st.container(border=True):
        st.subheader("Stage 3 · evaluate M4 communication")
        st.write(
            "This is the active experiment. It compares no communication, sender-local "
            "messages, frozen-GRU messages, an explicit innovation, and a learned "
            "receiver-conditioned message. The receiver predicts the target's next "
            "two-dimensional position."
        )
        st.markdown(
            "**Data:** deterministic tracking trajectories with two agents and a "
            "moving target.  **Train/validation:** episode-level 75%/25% split.  "
            "**Primary subset:** sender sees the target while receiver is blind.  "
            "**Cost:** transmitted `float32` payload bytes per evaluated step.  "
            "**Training:** local GRU frozen; B6 message projection and receiver head "
            "are learned from offline next-position labels."
        )
        st.caption(
            "M4 uses simulator-side receiver last-known target context as optimistic "
            "zero-cost side information. That assumption is explicitly recorded and "
            "is the first resource-accounting question for M5."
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
                    "Seed",
                    min_value=0,
                    value=int(defaults.get("seed", 0)),
                    key="m4_seed",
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
                    "Frozen GRU latent width",
                    min_value=1,
                    max_value=1_024,
                    value=int(model_defaults.get("latent_dim", 64)),
                    key="m4_latent_dim",
                )
                bottleneck_dim = st.number_input(
                    "B4 bottleneck floats",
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
                    "Frozen GRU training epochs",
                    min_value=1,
                    max_value=10_000,
                    value=int(training_defaults.get("world_model_epochs", 20)),
                    key="m4_world_model_epochs",
                )
                fusion_epochs = st.number_input(
                    "Message/head training epochs",
                    min_value=1,
                    max_value=10_000,
                    value=int(training_defaults.get("fusion_epochs", 250)),
                    key="m4_fusion_epochs",
                )
            submitted = st.form_submit_button(
                "Run M4 learned communication",
                type="primary",
                icon=":material/send:",
            )
        config_path = (
            paths.root / "configs" / "communication" / "m4_receiver_conditioned.yaml"
        )
        st.caption(f"Config: `{config_path}`")
        st.caption(
            f"Outputs: `{paths.m4_trajectory_path}`, `{paths.m4_metrics_path}`, "
            f"`{paths.m4_checkpoint_path}`, `{paths.m4_plot_path}`"
        )
        if submitted:
            try:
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
                        receiver_index=int(
                            communication_defaults.get("receiver_index", 1)
                        ),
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
                        validation_fraction=float(
                            defaults.get("validation_fraction", 0.25)
                        ),
                    )
                st.success(
                    f"M4 completed. Metrics, checkpoint, and figure are under "
                    f"`{summary.metrics_path.parent}`. Open **Inspect evidence** to "
                    "read the result."
                )
            # UI boundary: preserve the service error visibly.
            except Exception as error:
                st.error("M4 evaluation failed.")
                st.exception(error)


def _render_m5_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the accounting-only M5 resource audit after M4."""
    with st.container(border=True):
        st.subheader("Stage 4 · audit receiver-context cost (M5)")
        st.write(
            "M4 treated receiver context as free simulator-side information. "
            "M5 reuses the saved M4 predictions and adds the expected bytes for "
            "that context. It does not retrain a model or simulate packet loss, "
            "latency, or a wireless link."
        )
        st.markdown(
            "**Input:** saved M4 metrics.  **Primary output:** effective bytes per "
            "evaluated step = measured message payload + expected context bytes.  "
            "**Default:** fresh context exchange on every evaluated step.  "
            "**Interpretation:** counterfactual accounting, not a packet trace."
        )
        configured_frequency = float(defaults.get("context_refresh_frequency", 1.0))
        m4_available = paths.m4_metrics_path.exists()
        with st.form("m5-cost-audit-form", border=True):
            context_refresh_frequency = st.number_input(
                "Fresh context exchanges per evaluated step",
                min_value=0.0,
                max_value=1.0,
                value=configured_frequency,
                step=0.1,
                format="%.2f",
                key="m5_context_refresh_frequency",
                help=(
                    "0 reproduces M4's free-context accounting; 1 charges one "
                    "fresh context exchange for every evaluated transition."
                ),
            )
            submitted = st.form_submit_button(
                "Run M5 cost audit",
                type="primary",
                icon=":material/receipt_long:",
                disabled=not m4_available,
            )
        st.caption("Input M4 metrics: " + str(paths.m4_metrics_path))
        st.caption("Output M5 audit: " + str(paths.m5_cost_metrics_path))
        if not m4_available:
            st.caption("Run M4 above to enable this accounting audit.")
        if submitted:
            try:
                with st.spinner("Applying the receiver-context cost audit"):
                    audit = run_m5_cost_audit(
                        paths,
                        context_refresh_frequency=float(context_refresh_frequency),
                        config_path=str(
                            paths.root
                            / "configs"
                            / "communication"
                            / "m5_cost_audit.yaml"
                        ),
                    )
                st.success(
                    "M5 audit saved. It changes cost accounting only; prediction "
                    "errors are inherited from M4."
                )
                st.dataframe(
                    [
                        {
                            "message representation": row.name,
                            "measured bytes/step": row.measured_payload_bytes_per_step,
                            "context bytes/step": row.context_bytes_per_step,
                            "effective bytes/step": row.effective_bytes_per_step,
                            "focused MAE (inherited)": row.complementary_position_mae,
                        }
                        for row in audit.rows
                        if row.context_dimensions > 0
                    ],
                    hide_index=True,
                )
            except Exception as error:
                st.error("M5 cost audit failed.")
                st.exception(error)


def _render_m5_replication_controls(
    paths: WorkbenchPaths,
    defaults: dict[str, Any],
    m4_defaults: dict[str, Any],
) -> None:
    """Render the bounded repeated-seed check without adding another model."""
    with st.container(border=True):
        st.subheader("Stage 5 · repeat M4/M5 across seeds")
        st.write(
            "This check reruns the unchanged M4 evaluator for several seeds, then "
            "applies the M5 context-cost accounting to each run. It reports "
            "descriptive variability; it does not tune seeds or perform a "
            "significance test."
        )
        seed_defaults = [int(seed) for seed in defaults.get("seeds", [0, 1, 2, 3, 4])]
        start_seed_default = seed_defaults[0] if seed_defaults else 0
        seed_count_default = max(2, len(seed_defaults))
        configured_frequency = float(defaults.get("context_refresh_frequency", 1.0))
        with st.form("m5-seed-replication-form", border=True):
            left, right = st.columns(2)
            with left:
                start_seed = st.number_input(
                    "First seed",
                    min_value=0,
                    value=start_seed_default,
                    key="m5_replication_start_seed",
                )
                seed_count = st.number_input(
                    "Number of seeds",
                    min_value=2,
                    max_value=10,
                    value=seed_count_default,
                    key="m5_replication_seed_count",
                )
            with right:
                context_refresh_frequency = st.number_input(
                    "Context refresh frequency",
                    min_value=0.0,
                    max_value=1.0,
                    value=configured_frequency,
                    step=0.1,
                    format="%.2f",
                    key="m5_replication_context_frequency",
                    help="Expected fresh context exchanges per evaluated step.",
                )
                submitted = st.form_submit_button(
                    "Run repeated-seed check",
                    type="primary",
                    icon=":material/refresh:",
                )
        seeds = list(range(int(start_seed), int(start_seed) + int(seed_count)))
        source_config_path = (
            paths.root / "configs" / "communication" / "m4_receiver_conditioned.yaml"
        )
        st.caption(f"Seeds: `{seeds}` · source M4 config: `{source_config_path}`")
        st.caption(
            f"Outputs: `{paths.m5_seed_replication_metrics_path}`, "
            f"`{paths.m5_seed_replication_plot_path}`"
        )
        if submitted:
            try:
                with st.spinner(
                    f"Repeating the M4/M5 protocol for {len(seeds)} seeds on CPU"
                ):
                    replication = run_m5_seed_replication(
                        paths,
                        seeds=seeds,
                        m4_config=m4_defaults,
                        context_refresh_frequency=float(context_refresh_frequency),
                        config_path=str(
                            paths.root
                            / "configs"
                            / "communication"
                            / "m5_seed_replication.yaml"
                        ),
                    )
                paired = replication.to_dict()["paired_b4_b6"]
                st.success(
                    "Repeated-seed check saved. Open **Inspect evidence** to read "
                    "the paired values and descriptive spread."
                )
                st.write(
                    f"B6 was lower than B4 on "
                    f"{paired['b6_lower_error_count']}/{len(seeds)} seeds; "
                    f"mean B6 − B4 focused MAE was "
                    f"{paired['difference']['mean']:+.6f}."
                )
            except Exception as error:
                st.error("Repeated-seed check failed.")
                st.exception(error)


def _render_m3_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the retained M3 controls without presenting them as current."""
    st.write(
        "M3 is the previous baseline suite: B0–B4 compare sender-local raw and "
        "structured messages with a frozen GRU representation and fixed bottleneck. "
        "Use this only to reproduce or inspect the historical control."
    )
    st.caption(
        f"Outputs: `{paths.m3_metrics_path}`, `{paths.m3_checkpoint_path}`, "
        f"`{paths.m3_plot_path}`"
    )
    data_defaults = defaults.get("data", {})
    environment_defaults = defaults.get("environment", {})
    communication_defaults = defaults.get("communication", {})
    model_defaults = defaults.get("model", {})
    training_defaults = defaults.get("training", {})
    with st.form("m3-comparison-form", border=True):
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
        submitted = st.form_submit_button("Run M3 baseline suite")
    if not submitted:
        return
    try:
        with st.spinner("Training the frozen-GRU historical comparison on CPU"):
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
        st.success(f"M3 artifacts saved under `{summary.metrics_path.parent}`.")
    except Exception as error:  # UI boundary: preserve the service error visibly.
        st.error("M3 evaluation failed.")
        st.exception(error)


def _render_m2_controls(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the retained M2 ideal upper-bound control."""
    st.write(
        "M2 reads diagnostic ground truth to establish that the receiver blind spot "
        "contains useful information. It is an upper bound, not a deployable sensor "
        "or learned communication path."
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
    if not submitted:
        return
    try:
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
        st.success(f"M2 artifacts saved under `{summary.metrics_path.parent}`.")
    except Exception as error:  # UI boundary: preserve the service error visibly.
        st.error("M2 evaluation failed.")
        st.exception(error)


def _render_evidence(paths: WorkbenchPaths) -> None:
    """Explain the evaluation protocol, then show the latest evidence."""
    st.subheader("Inspect evidence")
    st.write(
        "This view answers what was evaluated, how it was evaluated, and where the "
        "result files are. Numbers without this context are not treated as claims."
    )
    _render_evaluation_protocol()
    _render_data_provenance(paths)
    _render_latest_m4(paths)
    _render_m5_cost_audit(paths)
    _render_m5_seed_replication(paths)
    _render_simulation(paths)
    _render_artifact_manifest(paths)
    with st.expander("Historical M1–M3 evidence"):
        _render_historical_evidence(paths)


def _render_evaluation_protocol() -> None:
    """Render the M4 evaluation contract in plain language."""
    st.subheader("What is evaluated")
    st.write(
        "The primary subset is the **sender-visible and receiver-blind** validation "
        "steps: the sender can see the target at that step, while the receiver cannot."
    )
    st.dataframe(
        [
            {
                "part": "Prediction target",
                "definition": "Target position at the next transition, (x, y)",
                "shape / unit": "2 values / simulator world units",
            },
            {
                "part": "Primary metric",
                "definition": "Mean absolute error across x and y",
                "shape / unit": "scalar / world units",
            },
            {
                "part": "Primary subset",
                "definition": "Sender-visible and receiver-blind validation steps",
                "shape / unit": "counted transitions",
            },
            {
                "part": "Secondary metric",
                "definition": "The same MAE over every held-out validation step",
                "shape / unit": "scalar / world units",
            },
            {
                "part": "Communication cost",
                "definition": "Payload bytes per evaluated step; float32 = 4 bytes",
                "shape / unit": "bytes / step",
            },
            {
                "part": "Training boundary",
                "definition": "GRU frozen; B6 projection and receiver head trained",
                "shape / unit": "offline supervised labels",
            },
        ],
        hide_index=True,
    )
    st.caption(
        "The episode split is 75% training and 25% validation. The focused subset is "
        "not a different dataset: it is a mask over held-out transitions where the "
        "sender has information the receiver lacks."
    )


def _render_data_provenance(paths: WorkbenchPaths) -> None:
    """Show the source configuration and visibility counts for the latest M4 run."""
    st.subheader("Where the evaluated data came from")
    metrics = load_m4_metrics(paths)
    if metrics is None:
        config_path = (
            paths.root / "configs" / "communication" / "m4_receiver_conditioned.yaml"
        )
        st.warning(f"No M4 metrics exist yet. The default source is `{config_path}`.")
        return
    visibility = metrics["visibility"]
    st.dataframe(
        [
            {"field": "Config", "value": str(metrics["config"])},
            {"field": "Seed", "value": str(metrics["seed"])},
            {
                "field": "Episodes × transitions",
                "value": f"{metrics['episodes']} × {metrics['horizon']}",
            },
            {"field": "Sensor range", "value": str(metrics["sensor_range"])},
            {
                "field": "Validation split",
                "value": (
                    f"episodes {metrics['validation_start']}–{metrics['episodes'] - 1}"
                ),
            },
            {
                "field": "Focused sender-only validation steps",
                "value": str(visibility["validation_sender_only_steps"]),
            },
            {
                "field": "All validation steps",
                "value": str(metrics["baselines"][0]["evaluated_steps"]),
            },
        ],
        hide_index=True,
    )
    st.caption(
        f"Trajectory source: `{metrics['trajectory_path']}` · metrics: "
        f"`{paths.m4_metrics_path}` · git commit recorded in JSON: "
        f"`{metrics['git_commit']}`"
    )


def _render_latest_m4(paths: WorkbenchPaths) -> None:
    """Render the latest M4 result with descriptive labels and caveats."""
    st.subheader("Latest M4 result")
    metrics = load_m4_metrics(paths)
    if metrics is None:
        st.warning("Run M4 from **Run pipeline** to create evidence.")
        return
    st.write(
        "The table below reports two views of the same held-out transitions: the "
        "focused sender-visible/receiver-blind error and the all-step validation "
        "error. Lower error is not automatically better if payload cost is higher."
    )
    _render_baseline_table(metrics, paths.m4_plot_path, "M4")
    analysis = metrics.get("message_analysis", {})
    if analysis:
        st.subheader("B6 message ablations")
        st.write(
            "Ablations replace B6's message after it is composed. They are "
            "diagnostics, not additional baselines: zeroing removes message content, "
            "while shuffling "
            "keeps the same message values but gives the receiver the wrong transition."
        )
        st.dataframe(
            [
                {
                    "condition": label.replace("_", " "),
                    "MAE · sender sees / receiver blind": values[
                        "complementary_position_mae"
                    ],
                    "MAE · all validation steps": values["position_mae"],
                }
                for label, values in analysis.items()
                if isinstance(values, dict) and "position_mae" in values
            ],
            hide_index=True,
        )
        st.caption(
            f"Ablation results are stored in `{paths.m4_metrics_path}` under "
            "`message_analysis`."
        )


def _render_m5_cost_audit(paths: WorkbenchPaths) -> None:
    """Render the M5 resource audit without presenting it as new prediction data."""
    st.subheader("M5 receiver-context cost audit")
    metrics = load_m5_cost_metrics(paths)
    if metrics is None:
        st.warning(
            "No M5 audit exists yet. Run the accounting action after M4 from "
            "Run pipeline."
        )
        return
    st.write(
        "M5 keeps every M4 prediction unchanged. The effective cost column adds "
        "the receiver-context values that B5 and B6 currently need when composing "
        "their messages."
    )
    st.dataframe(
        [
            {
                "message representation": _short_baseline_name(row["name"]),
                "measured payload bytes/step": row["measured_payload_bytes_per_step"],
                "context dimensions": row["context_dimensions"],
                "context bytes/refresh": row["context_bytes_per_refresh"],
                "effective bytes/step": row["effective_bytes_per_step"],
                "focused MAE inherited from M4": row["complementary_position_mae"],
            }
            for row in metrics["rows"]
        ],
        hide_index=True,
    )
    st.caption(
        "Source M4 metrics: "
        + str(metrics["source_metrics_path"])
        + " · context refresh frequency: "
        + f"{metrics['context_refresh_frequency']:.2f}"
    )
    st.info(
        "This is an explicit counterfactual accounting scenario, not a captured "
        "network trace. It does not yet model latency, packet loss, airtime, "
        "serialization headers, or context staleness.",
        icon=":material/warning:",
    )


def _render_m5_seed_replication(paths: WorkbenchPaths) -> None:
    """Render per-seed values and descriptive paired variability."""
    st.subheader("M5 repeated-seed replication")
    metrics = load_m5_seed_replication_metrics(paths)
    if metrics is None:
        st.warning(
            "No repeated-seed artifact exists yet. Run the check from **Run pipeline**."
        )
        return
    paired = metrics["paired_b4_b6"]
    difference = paired["difference"]
    st.write(
        f"This artifact repeats the unchanged M4/M5 protocol for "
        f"{metrics['seed_count']} "
        "seeds. The paired difference is **B6 focused MAE − B4 focused MAE**; "
        "negative values mean B6 is lower on that seed."
    )
    with st.container(horizontal=True):
        st.metric("Seed count", str(metrics["seed_count"]), border=True)
        st.metric(
            "Mean paired difference",
            f"{difference['mean']:+.4f}",
            help="B6 focused MAE minus B4 focused MAE.",
            border=True,
        )
        st.metric(
            "B6 lower-error seeds",
            f"{paired['b6_lower_error_count']}/{metrics['seed_count']}",
            border=True,
        )
    st.dataframe(
        [
            {
                "seed": row["seed"],
                "B4 focused MAE": row["b4_focused_mae"],
                "B6 focused MAE": row["b6_focused_mae"],
                "B6 − B4 focused MAE": row["difference_b6_minus_b4"],
            }
            for row in paired["per_seed"]
        ],
        hide_index=True,
    )
    st.caption(
        "Paired summary: mean "
        f"{difference['mean']:+.6f} · sample SD {difference['sample_std']:.6f} · "
        f"range [{difference['minimum']:+.6f}, {difference['maximum']:+.6f}]."
    )
    st.dataframe(
        [
            {
                "message representation": _short_baseline_name(row["name"]),
                "effective bytes/step": row["effective_bytes_per_step"],
                "focused MAE mean": row["focused_mae"]["mean"],
                "focused MAE sample SD": row["focused_mae"]["sample_std"],
                "focused MAE range": (
                    f"{row['focused_mae']['minimum']:.4f}–"
                    f"{row['focused_mae']['maximum']:.4f}"
                ),
            }
            for row in metrics["baseline_summaries"]
        ],
        hide_index=True,
    )
    if paths.m5_seed_replication_plot_path.exists():
        st.image(
            str(paths.m5_seed_replication_plot_path),
            caption="M5 repeated-seed focused-error spread and effective cost",
        )
    st.caption(
        f"Source config: `{metrics['source_config']}` · metrics: "
        f"`{paths.m5_seed_replication_metrics_path}` · plot: "
        f"`{paths.m5_seed_replication_plot_path}`"
    )
    st.info(
        "These are descriptive repeated-seed software results, not a significance "
        "test or a claim of generalization. The study does not add a new channel "
        "resource or M6 interpretability mechanism.",
        icon=":material/info:",
    )


def _render_baseline_table(
    metrics: dict[str, Any], plot_path: Path, milestone: str
) -> None:
    """Render a small result table whose column names explain the measurement."""
    st.dataframe(
        [
            {
                "message representation": _short_baseline_name(baseline["name"]),
                "payload / evaluated step (bytes)": baseline[
                    "bytes_per_evaluated_step"
                ],
                "total validation payload (bytes)": baseline["total_bytes"],
                "MAE · all validation steps": baseline["position_mae"],
                "MAE · sender sees / receiver blind": baseline[
                    "complementary_position_mae"
                ],
                "focused validation steps": baseline["complementary_steps"],
            }
            for baseline in metrics["baselines"]
        ],
        hide_index=True,
    )
    visibility = metrics["visibility"]
    if milestone in {"M3", "M4"}:
        st.caption(
            "Held-out visibility counts: "
            f"sender visible {visibility['validation_sender_visible_steps']:,} · "
            f"receiver blind {visibility['validation_receiver_blind_steps']:,} · "
            "sender visible + receiver blind "
            f"{visibility['validation_sender_only_steps']:,}."
        )
        equal_cost = metrics.get("equal_cost", {})
        st.caption(
            "Measured equal-cost check: B1/B4 "
            f"{equal_cost.get('raw_observation_bytes', '?')} vs "
            f"{equal_cost.get('fixed_bottleneck_bytes', '?')} bytes "
            f"(match={equal_cost.get('matches', False)})."
        )
        if milestone == "M4":
            st.caption(
                "Measured equal-cost check: B4/B6 "
                f"{equal_cost.get('fixed_bottleneck_bytes', '?')} vs "
                f"{equal_cost.get('receiver_conditioned_message_bytes', '?')} bytes "
                f"(match={equal_cost.get('matches_b4', False)})."
            )
    else:
        st.caption(
            "Visibility counts: "
            f"sender visible {visibility['sender_visible_steps']:,} · "
            f"receiver blind {visibility['receiver_blind_steps']:,} · "
            "sender visible + receiver blind "
            f"{visibility['sender_only_steps']:,}."
        )
    if plot_path.exists():
        st.image(
            str(plot_path),
            caption=f"{milestone}: prediction error versus measured payload cost",
        )
    if caveat := metrics.get("baseline_caveat"):
        st.info(caveat, icon=":material/warning:")


def _short_baseline_name(name: str) -> str:
    """Remove implementation shorthand while retaining baseline identity."""
    replacements = {
        "B0 no communication": "B0 · no communication",
        "B1 raw observation sharing": "B1 · raw observation sharing",
        "B2 sender structured state": "B2 · sender-local structured track",
        "B2 ideal structured state": "B2 · ideal structured-state upper bound",
        "B3 full GRU latent": "B3 · full frozen GRU representation",
        "B4 fixed learned bottleneck": "B4 · fixed learned bottleneck",
        "B5 explicit innovation/residual": "B5 · explicit innovation/residual",
        "B6 receiver-conditioned learned message": (
            "B6 · learned receiver-conditioned message"
        ),
    }
    return replacements.get(name, name)


def _render_simulation(paths: WorkbenchPaths) -> None:
    """Render a trajectory plot and state exactly which data it uses."""
    st.subheader("Trajectory view")
    trajectory_path = (
        paths.m4_trajectory_path
        if paths.m4_trajectory_path.exists()
        else paths.trajectory_path
    )
    trajectories = _load_trajectories(paths, trajectory_path)
    if trajectories is None:
        st.warning(
            "No trajectory artifact exists yet. Generate M1 trajectories or run M4 "
            "from **Run pipeline** first."
        )
        return
    st.caption(
        f"Showing `{trajectory_path}` · "
        f"{trajectories.num_episodes} episodes available · "
        "the target path is diagnostic ground truth."
    )
    episode = st.slider(
        "Episode to display",
        min_value=0,
        max_value=trajectories.num_episodes - 1,
        value=0,
        key="evidence_episode",
    )
    figure = tracking_scene_figure(
        trajectories.observations[episode],
        trajectories.ground_truth_state[episode],
    )
    st.pyplot(figure, clear_figure=True)
    st.caption(
        "Agent positions come from recorded local observations. Visibility is stored "
        "in the trajectory artifact and is not inferred from this image."
    )


def _render_artifact_manifest(paths: WorkbenchPaths) -> None:
    """Make artifact whereabouts and contents explicit."""
    st.subheader("Where the evidence lives")
    st.write(
        "These are the files produced by the current project services. A missing file "
        "means its stage has not been run; it is not silently regenerated while you "
        "inspect another view."
    )
    artifacts = [
        (
            "M4 trajectory data",
            paths.m4_trajectory_path,
            "observations, actions, next observations, diagnostic state, visibility",
            "M4 service",
        ),
        (
            "M4 metrics",
            paths.m4_metrics_path,
            "protocol, split counts, baseline errors, payload costs, "
            "ablations, caveats",
            "M4 service",
        ),
        (
            "M4 checkpoint",
            paths.m4_checkpoint_path,
            "frozen GRU state plus B6 message/head state",
            "M4 service",
        ),
        (
            "M4 trade-off figure",
            paths.m4_plot_path,
            "prediction error versus measured payload bytes",
            "M4 service",
        ),
        (
            "M5 cost audit",
            paths.m5_cost_metrics_path,
            "measured payload plus context-adjusted bytes and inherited MAE",
            "M5 cost-audit service",
        ),
        (
            "M5 repeated-seed metrics",
            paths.m5_seed_replication_metrics_path,
            "per-seed errors, descriptive spread, paired B4/B6 differences",
            "M5 replication service",
        ),
        (
            "M5 repeated-seed figure",
            paths.m5_seed_replication_plot_path,
            "paired seed variation and effective-cost error summary",
            "M5 replication service",
        ),
        (
            "M1 trajectory data",
            paths.trajectory_path,
            "general tracking trajectories for the M1 path",
            "trajectory service",
        ),
        (
            "M1 metrics/checkpoint/figure",
            paths.metrics_path,
            "training curves, model metadata, checkpoint, rollout figure",
            "M1 service",
        ),
        (
            "Book HTML entry point",
            paths.docs_html_path,
            "navigable rendered technical book",
            "Quarto",
        ),
        (
            "Book PDF",
            paths.docs_pdf_path,
            "paginated rendered technical book",
            "Quarto",
        ),
    ]
    st.dataframe(
        [
            {
                "artifact": label,
                "status": "available" if path.exists() else "missing",
                "path": str(path),
                "created by": producer,
                "contents": contents,
            }
            for label, path, contents, producer in artifacts
        ],
        hide_index=True,
    )


def _render_historical_evidence(paths: WorkbenchPaths) -> None:
    """Keep older evidence discoverable without mixing it into current M4 results."""
    m1_metrics = load_metrics(paths)
    if m1_metrics is not None:
        st.write(
            "**M1:** held-out next-observation prediction; "
            f"metrics `{paths.metrics_path}`; "
            f"rollout figure `{paths.rollout_plot_path}`."
        )
    for label, loader, metric_path, plot_path in (
        ("M2", load_m2_metrics, paths.m2_metrics_path, paths.m2_plot_path),
        ("M3", load_m3_metrics, paths.m3_metrics_path, paths.m3_plot_path),
    ):
        metrics = loader(paths)
        if metrics is None:
            st.write(f"**{label}:** no artifact at `{metric_path}`.")
            continue
        st.write(
            f"**{label}:** `{metric_path}` contains the historical comparison and "
            f"`{plot_path}` contains its measured-cost figure."
        )


def _render_book(paths: WorkbenchPaths) -> None:
    """Render and expose the canonical HTML/PDF book outputs."""
    st.subheader("Read the book")
    st.write(
        "The book is the explanatory record of the project. After changing a `.qmd`, "
        "bibliography, or book configuration, render both formats here and verify "
        "the paths below."
    )
    with st.container(border=True):
        st.subheader("Fresh build")
        st.write(
            "Quarto renders the modular sources into a navigable HTML book and a "
            "paginated PDF. The workbench captures the command output instead of "
            "hiding a failure behind a spinner."
        )
        if st.button(
            "Freshly render HTML + PDF",
            type="primary",
            icon=":material/refresh:",
        ):
            with st.spinner("Rendering the Quarto book"):
                build = build_documentation(paths)
            if build.succeeded:
                st.success("Documentation rendered successfully.")
            else:
                st.error(
                    f"Documentation render failed with exit code {build.returncode}."
                )
            with st.expander("Captured Quarto output"):
                st.code((build.stdout + "\n" + build.stderr).strip()[-12_000:])

    st.subheader("Canonical outputs")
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
        with st.expander("Preview the HTML entry point"):
            st.html(paths.docs_html_path.read_text())
    else:
        st.warning("No HTML output exists yet. Render the book first.")


def _run_smoke(paths: WorkbenchPaths) -> None:
    """Run the fixed simulator smoke command and display captured output."""
    try:
        with st.spinner("Checking the contract fixture and MPE2 adapter"):
            smoke = run_simulator_smoke(paths)
        if smoke.succeeded:
            st.success("Simulator smoke test passed.")
        else:
            st.error(f"Simulator smoke test failed with exit code {smoke.returncode}.")
        with st.expander("Captured smoke-test output"):
            st.code((smoke.stdout + "\n" + smoke.stderr).strip())
    except Exception as error:  # UI boundary: preserve the service error visibly.
        st.error("Simulator smoke test could not be started.")
        st.exception(error)


def _load_trajectories(
    paths: WorkbenchPaths, artifact_path: Path | None = None
) -> TrajectoryBatch | None:
    """Load a named trajectory artifact without hiding deserialization errors."""
    path = artifact_path or paths.trajectory_path
    if not path.exists():
        return None
    try:
        return TrajectoryBatch.load(path)
    except (OSError, KeyError, ValueError, TypeError) as error:
        st.error(f"Could not load trajectory artifact `{path}`: {error}")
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


main()
