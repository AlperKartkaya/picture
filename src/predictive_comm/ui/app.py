"""Small Streamlit workbench that teaches the pipeline before exposing results."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import streamlit as st
import yaml

from predictive_comm.data import TrajectoryBatch
from predictive_comm.ui.services import (
    CommandResult,
    WorkbenchPaths,
    build_documentation,
    build_tracking_step_trace,
    generate_trajectories,
    load_m2_metrics,
    load_m4_metrics,
    load_m5_cost_metrics,
    load_m5_seed_replication_metrics,
    load_metrics,
    run_simulator_smoke,
    train_m1,
)

VIEWS = ("Understand one step", "Run the basics", "Recorded evidence")
OBSERVATION_FIELDS = (
    "agent x",
    "agent y",
    "agent velocity x",
    "agent velocity y",
    "relative target x",
    "relative target y",
    "target visible",
)


def main() -> None:
    """Render the local teaching workbench."""
    st.set_page_config(
        page_title="Predictive communication, step by step",
        page_icon=":material/route:",
        layout="centered",
    )
    paths = WorkbenchPaths(_repository_root())

    with st.sidebar:
        st.header("Learning path")
        view = st.radio("Choose a view", VIEWS, key="workbench_view")
        st.caption("Start with one transition. Aggregate experiments come later.")

    st.title("Predictive communication, step by step")
    st.caption(
        "A two-agent software fixture. No physical vehicle, live radio, or "
        "deployment is represented here."
    )

    if view == "Understand one step":
        _render_trace(paths)
    elif view == "Run the basics":
        _render_basic_actions(paths)
    else:
        _render_recorded_evidence(paths)


def _render_trace(paths: WorkbenchPaths) -> None:
    """Explain one real transition from an existing trajectory artifact."""
    source = paths.m2_trajectory_path
    if not source.exists():
        st.error(
            f"The teaching trajectory is missing: `{source}`. "
            "Open **Run the basics** and generate trajectories."
        )
        return

    trajectories = TrajectoryBatch.load(str(source))
    trace = build_tracking_step_trace(
        observations=trajectories.observations,
        ground_truth_state=trajectories.ground_truth_state,
        visibility=trajectories.visibility,
        dt=0.1,
    )

    st.markdown(
        "This page selects the first recorded step where the **sender can see the "
        "target while the receiver cannot**. Nothing below is a made-up UI example."
    )
    st.caption(
        f"Source: `{source}` · episode {trace.episode} · step {trace.step} · "
        "all values are float32 unless stated otherwise."
    )

    st.subheader("1. The world state")
    st.write(
        "The simulator stores diagnostic ground truth so we can evaluate predictions. "
        "The local model does not receive this row directly."
    )
    velocity = trace.structured_message[2:]
    st.dataframe(
        [
            {
                "quantity": "target position at t",
                "shape": "[2]",
                "x": float(trace.current_target[0]),
                "y": float(trace.current_target[1]),
            },
            {
                "quantity": "target velocity",
                "shape": "[2]",
                "x": float(velocity[0]),
                "y": float(velocity[1]),
            },
            {
                "quantity": "target position at t+1",
                "shape": "[2]",
                "x": float(trace.next_target[0]),
                "y": float(trace.next_target[1]),
            },
        ],
        hide_index=True,
    )
    st.code(
        "target[t+1] = target[t] + velocity[t] * dt\n"
        f"dt = 0.1  ->  target[t+1] = {trace.next_target.round(4).tolist()}",
        language="text",
    )

    st.subheader("2. What the agents receive")
    st.write(
        "Each agent receives exactly seven local values. A hidden target has zero "
        "relative-target coordinates and `target visible = 0`; the receiver is not "
        "given the diagnostic world row above."
    )
    st.dataframe(
        [
            {
                "field": field,
                "sender value": float(trace.sender_observation[index]),
                "receiver value": float(trace.receiver_observation[index]),
            }
            for index, field in enumerate(OBSERVATION_FIELDS)
        ],
        hide_index=True,
    )

    st.subheader("3. What the receiver must predict")
    st.markdown(
        "The target is **the next target position**, a vector with shape `[2]`. "
        "The error shown here is mean absolute error over x and y."
    )
    st.code(
        "input: receiver observation history + receiver actions\n"
        "output: predicted target position at t+1, shape [2]\n"
        "metric: mean(abs(prediction - target))",
        language="text",
    )

    st.subheader("4. What communication changes")
    st.write(
        "First use the simplest possible comparison. B0 sends nothing and carries "
        "forward the receiver's last locally seen target position. B2 sends four "
        "ground-truth floats as an ideal upper bound."
    )
    st.dataframe(
        [
            {
                "case": "B0 · no communication",
                "message": "none",
                "payload": "0 bytes",
                "prediction [x, y]": _vector(trace.no_communication_prediction),
                "MAE": trace.no_communication_mae,
            },
            {
                "case": "B2 · ideal structured upper bound",
                "message": "[target x, target y, velocity x, velocity y]",
                "payload": "16 bytes",
                "prediction [x, y]": _vector(trace.with_communication_prediction),
                "MAE": trace.with_communication_mae,
            },
        ],
        hide_index=True,
    )
    st.success(
        "This transition proves only that the fixture contains information the "
        "sender has and the receiver lacks. It does not prove that a learned message "
        "is best.",
        icon=":material/check_circle:",
    )

    with st.expander("Where every value comes from"):
        st.markdown(
            "- Environment contract: `src/predictive_comm/envs/tracking.py`\n"
            "- Trajectory tensors: `src/predictive_comm/data.py`\n"
            "- This trace: `build_tracking_step_trace` in "
            "`src/predictive_comm/ui/services.py`\n"
            "- B0/B2 aggregate evaluation: "
            "`src/predictive_comm/evaluation/communication.py`\n"
            f"- Recorded artifact: `{source}`"
        )
        st.caption(
            "B2 reads simulator diagnostic state. It is an oracle upper bound, not a "
            "deployable sensor or learned communicator."
        )


def _render_basic_actions(paths: WorkbenchPaths) -> None:
    """Expose only the prerequisites needed to reproduce the teaching path."""
    st.subheader("Run the basics")
    st.write(
        "Run these in order. The buttons call the same project-owned Python services "
        "used by the scripts; outputs and failures remain visible."
    )
    st.code(
        "configs/tracking.yaml\nconfigs/world_model/gru.yaml",
        language="text",
    )

    if st.button("Run simulator smoke test", icon=":material/play_arrow:"):
        _show_command(run_simulator_smoke(paths))

    tracking = _read_yaml(paths.root / "configs" / "tracking.yaml")
    tracking_data = tracking["data"]
    if st.button("Generate teaching trajectories", icon=":material/database:"):
        _show_action(
            lambda: generate_trajectories(
                paths,
                episodes=int(tracking_data["episodes"]),
                horizon=int(tracking_data["horizon"]),
                seed=int(tracking["seed"]),
                environment=tracking["environment"],
            ),
            success=f"Wrote `{paths.trajectory_path}`",
        )

    model = _read_yaml(paths.root / "configs" / "world_model" / "gru.yaml")
    if st.button(
        "Train the small GRU",
        icon=":material/model_training:",
        disabled=not paths.trajectory_path.exists(),
    ):
        trajectories = TrajectoryBatch.load(str(paths.trajectory_path))
        _show_action(
            lambda: train_m1(
                paths,
                trajectories,
                seed=int(model["data"]["seed"]),
                observation_dim=int(model["model"]["observation_dim"]),
                action_dim=int(model["model"]["action_dim"]),
                encoder_dim=int(model["model"]["encoder_dim"]),
                latent_dim=int(model["model"]["latent_dim"]),
                epochs=int(model["training"]["epochs"]),
                learning_rate=float(model["training"]["learning_rate"]),
                validation_fraction=float(model["validation_fraction"]),
            ),
            success=f"Wrote `{paths.metrics_path}` and `{paths.checkpoint_path}`",
        )

    if st.button("Render HTML + PDF book", icon=":material/menu_book:"):
        _show_command(build_documentation(paths))

    st.caption(
        "Full communication comparisons stay in the CLI. They are recorded "
        "evidence, not prerequisites for understanding the observation contract."
    )


def _render_recorded_evidence(paths: WorkbenchPaths) -> None:
    """Summarize prior runs without turning them into the entry point."""
    st.subheader("What has actually been run")
    st.write(
        "These rows are local software artifacts. An available file means the code "
        "produced it; it does not prove physical, live-network, or broad scientific "
        "acceptance."
    )
    records = [
        ("Local prediction", paths.metrics_path, "GRU predicts the next observation"),
        (
            "Information gap",
            paths.m2_metrics_path,
            "no communication versus an ideal structured upper bound",
        ),
        (
            "Conditioned message",
            paths.m4_metrics_path,
            "learned receiver-conditioned comparison",
        ),
        (
            "Context cost",
            paths.m5_cost_metrics_path,
            "receiver-context byte accounting",
        ),
        (
            "Seed repetition",
            paths.m5_seed_replication_metrics_path,
            "five-seed descriptive replication",
        ),
    ]
    st.dataframe(
        [
            {
                "stage": stage,
                "status": "available" if path.exists() else "missing",
                "meaning": meaning,
                "artifact": str(path),
            }
            for stage, path, meaning in records
        ],
        hide_index=True,
    )

    m1 = load_metrics(paths)
    if m1:
        with st.expander("Local predictive model"):
            st.write(
                f"Held-out rollout position MAE changed from "
                f"`{m1['position_mae_first']:.4f}` at the first step to "
                f"`{m1['position_mae_last']:.4f}` at the last step."
            )
            st.caption(
                f"Config: `configs/world_model/gru.yaml` · seed {m1['seed']} · "
                f"metrics `{paths.metrics_path}`"
            )

    m2 = load_m2_metrics(paths)
    if m2:
        with st.expander("Why communication can help", expanded=True):
            st.dataframe(
                [
                    {
                        "baseline": row["name"],
                        "focused MAE": row["complementary_position_mae"],
                        "bytes / step": row["bytes_per_evaluated_step"],
                    }
                    for row in m2["baselines"]
                ],
                hide_index=True,
            )
            st.caption(m2["baseline_caveat"])

    st.subheader("Receiver-conditioned and context-cost evidence")
    m4 = load_m4_metrics(paths)
    m5 = load_m5_cost_metrics(paths)
    seeds = load_m5_seed_replication_metrics(paths)
    if m4 and m5 and seeds:
        b4 = _baseline(m4, "B4 fixed learned bottleneck")
        b6 = _baseline(m4, "B6 receiver-conditioned learned message")
        paired = seeds["paired_b4_b6"]
        b4_mae = b4["complementary_position_mae"]
        b6_mae = b6["complementary_position_mae"]
        st.markdown(
            f"At the recorded seed, B4 focused MAE is `{b4_mae:.4f}` "
            f"and B6 is `{b6_mae:.4f}`. Across "
            f"{seeds['seed_count']} seeds, mean paired B6-B4 difference is "
            f"`{paired['difference']['mean']:.4f}`."
        )
        st.warning(
            "This does not prove B6 is generally superior. B6 uses receiver context; "
            "the audit charges expected bytes for that context but still does not "
            "simulate a radio protocol.",
            icon=":material/warning:",
        )
        with st.expander("Open the recorded comparison figures"):
            if paths.m4_plot_path.exists():
                st.image(str(paths.m4_plot_path), caption=str(paths.m4_plot_path))
            if paths.m5_seed_replication_plot_path.exists():
                st.image(
                    str(paths.m5_seed_replication_plot_path),
                    caption=str(paths.m5_seed_replication_plot_path),
                )
    else:
        st.caption(
            "One or more advanced artifacts are missing; nothing is regenerated."
        )

    if paths.docs_pdf_path.exists():
        st.download_button(
            "Download PDF",
            data=paths.docs_pdf_path.read_bytes(),
            file_name=paths.docs_pdf_path.name,
            mime="application/pdf",
            icon=":material/download:",
        )
    st.caption(
        f"HTML book: `{paths.docs_html_path}`\n\nPDF book: `{paths.docs_pdf_path}`"
    )


def _show_action(action: Callable[[], Any], *, success: str) -> None:
    """Run a local action and keep its exact failure visible."""
    try:
        action()
    except Exception as error:
        st.exception(error)
    else:
        st.success(success, icon=":material/check_circle:")


def _show_command(result: CommandResult) -> None:
    """Show a fixed command, its output, and its failure status."""
    st.code(" ".join(result.command), language="bash")
    if result.stdout:
        st.code(result.stdout, language="text")
    if result.stderr:
        st.code(result.stderr, language="text")
    if result.succeeded:
        st.success("Command completed.", icon=":material/check_circle:")
    else:
        st.error(f"Command failed with exit code {result.returncode}.")


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a required canonical config; malformed input is an explicit failure."""
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping in {path}")
    return payload


def _baseline(metrics: dict[str, Any], name: str) -> dict[str, Any]:
    for row in metrics["baselines"]:
        if row["name"] == name:
            return row
    raise KeyError(f"missing baseline: {name}")


def _vector(values: Any) -> str:
    return str([round(float(value), 4) for value in values])


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


main()
