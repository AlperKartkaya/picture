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
    load_metrics,
    run_m2_structured_comparison,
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
        "M2 now compares causal no-communication with an ideal structured-state "
        "upper bound. Learned communication remains deliberately out of scope."
    )

    m2_defaults = _load_config(
        paths.root / "configs" / "communication" / "m2_structured.yaml"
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
        _render_communication(paths, m2_defaults)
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
    columns = st.columns(5)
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
    columns[4].metric(
        "M2 comparison",
        "ready" if paths.m2_metrics_path.exists() else "not evaluated",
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


def _render_communication(paths: WorkbenchPaths, defaults: dict[str, Any]) -> None:
    """Render the M2 communication-need experiment controls and evidence."""
    st.subheader("M2: establish a communication need")
    st.write(
        "The receiver predicts the target's next position. B0 keeps its last "
        "locally observed position; B2 sends an ideal four-float structured track."
    )
    st.caption(
        "B2 reads diagnostic ground truth to form an explicit upper bound. It is "
        "not a deployable sensor path or a learned message policy."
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
        )
        horizon = st.number_input(
            "Transitions per episode",
            min_value=1,
            max_value=10_000,
            value=int(data_defaults.get("horizon", 32)),
        )
        seed = st.number_input("Seed", min_value=0, value=int(defaults.get("seed", 0)))
        sensor_range = st.number_input(
            "Sensor range",
            min_value=0.05,
            max_value=3.0,
            value=float(environment_defaults.get("sensor_range", 0.6)),
            step=0.05,
            format="%.2f",
        )
        submitted = st.form_submit_button("Run M2 comparison", type="primary")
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
        st.warning("Run the comparison to create the M2 evidence artifacts.")
        return
    baselines = metrics["baselines"]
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
            for baseline in baselines
        ],
        hide_index=True,
    )
    visibility = metrics["visibility"]
    st.caption(
        f"Sender-visible steps: {visibility['sender_visible_steps']:,} · "
        f"receiver-blind steps: {visibility['receiver_blind_steps']:,} · "
        f"sender-only steps: {visibility['sender_only_steps']:,}"
    )
    if paths.m2_plot_path.exists():
        st.image(str(paths.m2_plot_path), caption="M2 prediction quality vs payload")
    st.info(
        metrics.get(
            "baseline_caveat",
            "B2 reads diagnostic ground truth and is an ideal structured-state "
            "upper bound, not a deployable sensor or learned communicator.",
        )
    )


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
          communication [label="M2 structured\ncomparison"];
          future [label="M3 learned\ncommunication", style="rounded,dashed"];
          world -> data -> model -> rollout -> communication -> future;
        }
        """,
        width="stretch",
    )
    st.markdown(
        "M1 predicts locally. M2 now measures the receiver's blind spots and the "
        "payload cost of an ideal structured message; M3 will add learned messages."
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
