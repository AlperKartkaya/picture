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
    run_m2_structured_comparison,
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
            "This view needs the narrow-range communication fixture, not the M1 "
            "training data generated in Run the basics."
        )
        config_path = "configs/communication/m2_structured.yaml"
        config = _read_yaml(paths.root / config_path)
        st.caption(
            f"Config: `{config_path}` · seed {config['seed']} · "
            f"output trajectory: `{source}` · metrics: `{paths.m2_metrics_path}`"
        )
        if st.button("Generate the missing teaching example"):
            try:
                run_m2_structured_comparison(
                    paths,
                    episodes=int(config["data"]["episodes"]),
                    horizon=int(config["data"]["horizon"]),
                    seed=int(config["seed"]),
                    sensor_range=float(config["environment"]["sensor_range"]),
                    dt=float(config["environment"]["dt"]),
                    world_limit=float(config["environment"]["world_limit"]),
                    **config["communication"],
                    config_path=config_path,
                )
            except Exception as error:
                st.error(f"Teaching example generation failed: {error}")
            else:
                st.rerun()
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
        "This is a short, ordered path from checking the simulator to rendering the "
        "book. Each stage names what it reads and what it writes."
    )

    tracking = _read_yaml(paths.root / "configs" / "tracking.yaml")
    tracking_data = tracking["data"]
    model = _read_yaml(paths.root / "configs" / "world_model" / "gru.yaml")

    with st.container(border=True):
        st.markdown("#### 1. Check the simulator contract")
        st.write(
            "Runs the small deterministic environment smoke check. This verifies the "
            "software observation/action interface; it does not train a model."
        )
        st.caption("Input: project environment code · Output: captured command result")
        if st.button("Run simulator smoke test", icon=":material/play_arrow:"):
            _show_command(run_simulator_smoke(paths))

    with st.container(border=True):
        st.markdown("#### 2. Generate the M1 teaching data")
        st.write(
            f"Generates {int(tracking_data['episodes'])} scripted episodes with "
            f"{int(tracking_data['horizon'])} steps per episode using seed "
            f"{int(tracking['seed'])}."
        )
        st.caption(
            "Config: `configs/tracking.yaml`  \n"
            f"Output trajectory: `{paths.trajectory_path}`"
        )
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

    with st.container(border=True):
        st.markdown("#### 3. Train and evaluate the local predictor")
        st.write(
            "Reads the generated trajectory, trains the small GRU, and evaluates its "
            "next-observation rollout on the held-out final 25% of episodes."
        )
        st.caption(
            "Config: `configs/world_model/gru.yaml`  \n"
            f"Input trajectory: `{paths.trajectory_path}`  \n"
            f"Outputs: `{paths.metrics_path}`, `{paths.checkpoint_path}`, and "
            f"`{paths.rollout_plot_path}`"
        )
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
                    embedding_dim=int(model["model"]["embedding_dim"]),
                    latent_dim=int(model["model"]["latent_dim"]),
                    epochs=int(model["training"]["epochs"]),
                    learning_rate=float(model["training"]["learning_rate"]),
                    validation_fraction=float(model["validation_fraction"]),
                ),
                success=f"Wrote `{paths.metrics_path}` and `{paths.checkpoint_path}`",
            )

    with st.container(border=True):
        st.markdown("#### 4. Rebuild the descriptive book")
        st.write(
            "Renders the checked-in Quarto sources into the canonical HTML and PDF "
            "deliverables. The captured renderer output remains visible below."
        )
        st.caption(f"HTML: `{paths.docs_html_path}`  \nPDF: `{paths.docs_pdf_path}`")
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
        "Read this page as an evidence trail: first the evaluation rule, then the "
        "recorded stages, and finally the advanced comparison."
    )
    st.markdown(
        "These are **local software artifacts**. Their presence does not prove "
        "physical operation, live-network behavior, or broad scientific acceptance."
    )

    with st.container(border=True):
        st.markdown("#### Evaluation contract")
        st.markdown(
            "- **Prediction target for M1:** agent 0's own next local `(x, y)` "
            "position during an observation rollout.\n"
            "- **Prediction target for M2–M5:** the target's next `(x, y)` position. "
            "Both use simulator coordinate units, with no metre conversion.\n"
            "- **Error measure:** mean absolute error (MAE), the average absolute "
            "difference across the two coordinates; lower is better.\n"
            "- **Focused subset:** steps where the sender sees the target and the "
            "receiver does not. Tables call this **sender-visible / receiver-blind "
            "MAE**. M2 uses its full generated fixture. The default M4 and repeated-"
            "seed protocol uses the held-out final 25% of episodes; the separate cost "
            "audit inherits recorded M4 errors and does not store the split itself.\n"
            "- **Communication cost:** float32 payload bytes per evaluated step. M5 "
            "adds expected receiver-context delivery bytes at the configured refresh "
            "frequency; it is accounting, not a radio simulation."
        )
        st.caption(
            "M1 evaluates local next-observation rollout on held-out episodes. M2-M5 "
            "evaluate next-target-position predictions under communication baselines."
        )

    st.markdown("#### Artifact map")
    st.write(
        "Status means only that the named local metrics file exists. Open a stage "
        "below for its input data, config, checkpoint, and figure paths."
    )
    records = [
        (
            "M1 · local prediction",
            paths.metrics_path,
            "Held-out GRU next-observation metrics",
        ),
        (
            "M2 · information gap",
            paths.m2_metrics_path,
            "B0 versus ideal B2 on the focused subset",
        ),
        (
            "M4 · learned communication",
            paths.m4_metrics_path,
            "Seven baselines, ablations, split, and provenance",
        ),
        (
            "M5 · context cost",
            paths.m5_cost_metrics_path,
            "Expected receiver-context byte accounting",
        ),
        (
            "M5 · seed repetition",
            paths.m5_seed_replication_metrics_path,
            "Five-seed descriptive paired summaries",
        ),
    ]
    st.dataframe(
        [
            {
                "stage": stage,
                "status": "available" if path.exists() else "missing",
                "contains": meaning,
            }
            for stage, path, meaning in records
        ],
        hide_index=True,
    )

    missing = [(stage, path) for stage, path, _ in records if not path.exists()]
    if missing:
        st.warning("Some recorded evidence is unavailable in this checkout.")
        for stage, path in missing:
            st.caption(f"{stage}: missing `{path}`")
        st.caption(
            "Reproduction commands and configs are listed in the book's worked "
            "evidence chapter and README. M1 can be regenerated in Run the basics; "
            "the missing M2 teaching fixture can be generated in Understand one step."
        )

    m1 = load_metrics(paths)
    if m1:
        with st.expander("M1 · Local predictive model"):
            st.write(
                "This evaluates agent 0's own local x/y position fields during a "
                "held-out multi-step rollout. The coordinate MAE changed from "
                f"`{m1['position_mae_first']:.4f}` at the first step to "
                f"`{m1['position_mae_last']:.4f}` at the last step."
            )
            st.caption(
                f"Split: final {float(m1['validation_fraction']):.0%} of episodes · "
                f"config: `configs/world_model/gru.yaml` · seed: {m1['seed']}  \n"
                f"Input trajectory: `{paths.trajectory_path}`  \n"
                f"Metrics: `{paths.metrics_path}` · checkpoint: "
                f"`{paths.checkpoint_path}` · figure: `{paths.rollout_plot_path}`"
            )

    m2 = load_m2_metrics(paths)
    if m2:
        with st.expander("M2 · Why communication can help", expanded=True):
            st.write(
                "This comparison isolates the information gap. It evaluates the next "
                "target position only on steps where the sender sees the target and "
                "the receiver is blind. B2 reads simulator diagnostic state and is an "
                "ideal upper bound."
            )
            st.dataframe(
                [
                    {
                        "baseline": row["name"],
                        "sender-visible / receiver-blind MAE": row[
                            "complementary_position_mae"
                        ],
                        "payload bytes / evaluated step": row[
                            "bytes_per_evaluated_step"
                        ],
                        "focused steps": row["complementary_steps"],
                    }
                    for row in m2["baselines"]
                ],
                hide_index=True,
            )
            st.caption(m2["baseline_caveat"])
            st.caption(
                f"Config: `{m2['config']}` · seed: {m2['seed']}  \n"
                f"Input trajectory: `{m2['trajectory_path']}` · metrics: "
                f"`{paths.m2_metrics_path}` · figure: `{paths.m2_plot_path}`"
            )

    st.subheader("Receiver-conditioned and context-cost evidence")
    st.caption(
        "Each file is read independently. Presence beside another file does not prove "
        "that both came from the same run. In particular, rerunning M4 does not update "
        "an older cost audit or seed-replication artifact."
    )
    m4 = load_m4_metrics(paths)
    m5 = load_m5_cost_metrics(paths)
    seeds = load_m5_seed_replication_metrics(paths)

    with st.expander("M4 · Equal-payload learned-message comparison"):
        if m4:
            b4 = _baseline(m4, "B4 fixed learned bottleneck")
            b6 = _baseline(m4, "B6 receiver-conditioned learned message")
            st.write(
                "B4 and B6 each send seven float32 values (28 bytes). B6 also uses a "
                "nine-value receiver context. The table evaluates the next target "
                "position on the sender-visible / receiver-blind validation steps."
            )
            st.dataframe(
                [
                    {
                        "baseline": baseline["name"],
                        "focused MAE": baseline["complementary_position_mae"],
                        "payload bytes / step": baseline["bytes_per_evaluated_step"],
                        "focused steps": baseline["complementary_steps"],
                    }
                    for baseline in (b4, b6)
                ],
                hide_index=True,
            )
            st.caption(
                f"Config: `{m4['config']}` · seed: {m4['seed']} · split: final "
                f"{(m4['episodes'] - m4['validation_start']) / m4['episodes']:.0%} of "
                "episodes  \n"
                f"Input trajectory: `{m4['trajectory_path']}` · metrics: "
                f"`{paths.m4_metrics_path}` · checkpoint: "
                f"`{paths.m4_checkpoint_path}` · figure: `{paths.m4_plot_path}`"
            )
            if paths.m4_plot_path.exists():
                st.image(str(paths.m4_plot_path), caption=str(paths.m4_plot_path))
            else:
                st.caption(
                    f"Optional figure missing: `{paths.m4_plot_path}`. The numeric "
                    "metrics above remain available."
                )
        else:
            st.info(f"Metrics file missing: `{paths.m4_metrics_path}`")
            st.caption(
                "Prerequisite: the locked project environment and "
                "`configs/communication/m4_receiver_conditioned.yaml`. The script "
                "generates its own trajectories, metrics, checkpoint, and figure."
            )
            st.code(
                "uv run python scripts/evaluate_learned_communication.py --config "
                "configs/communication/m4_receiver_conditioned.yaml",
                language="bash",
            )

    with st.expander("M5 · Receiver-context cost audit"):
        if m5:
            st.write(
                "This audit reuses recorded M4 prediction errors and charges the "
                "receiver context at refresh frequency "
                f"`{m5['context_refresh_frequency']}`. It changes byte accounting; "
                "it does not retrain a model or recompute predictions."
            )
            st.dataframe(
                [
                    {
                        "baseline": row["name"],
                        "focused MAE (inherited)": row["complementary_position_mae"],
                        "message bytes / step": row["measured_payload_bytes_per_step"],
                        "context bytes / step": row["context_bytes_per_step"],
                        "effective bytes / step": row["effective_bytes_per_step"],
                    }
                    for row in m5["rows"]
                ],
                hide_index=True,
            )
            st.caption(
                f"Config: `{m5['config']}` · source metrics recorded in the audit: "
                f"`{m5['source_metrics_path']}` · audit: "
                f"`{paths.m5_cost_metrics_path}`"
            )
            st.caption(
                "The audit JSON does not separately record the source seed or split. "
                "Use its named source metrics file to verify those fields when that "
                "exact source file is available."
            )
            st.caption(
                "This accounting stage has no separate figure. Its JSON rows are "
                "the complete output."
            )
        else:
            st.info(f"Metrics file missing: `{paths.m5_cost_metrics_path}`")
            st.caption(
                "Prerequisite: this audit requires "
                "`experiments/artifacts/m4_metrics.json`; reproduce M4 first if that "
                "source file is absent."
            )
            st.code(
                "uv run python scripts/evaluate_m5_cost.py --config "
                "configs/communication/m5_cost_audit.yaml",
                language="bash",
            )

    with st.expander("M5 · Repeated-seed comparison"):
        if seeds:
            paired = seeds["paired_b4_b6"]
            st.write(
                f"This reruns the unchanged comparison across {seeds['seed_count']} "
                "seeds. The paired difference is B6 focused MAE minus B4 focused "
                "MAE; negative means B6 had lower error in that run."
            )
            st.dataframe(
                [
                    {
                        "seed": row["seed"],
                        "B4 focused MAE": row["b4_focused_mae"],
                        "B6 focused MAE": row["b6_focused_mae"],
                        "B6 - B4": row["difference_b6_minus_b4"],
                    }
                    for row in paired["per_seed"]
                ],
                hide_index=True,
            )
            st.write(
                f"Mean paired difference: `{paired['difference']['mean']:.4f}` · "
                f"B6 lower-error runs: `{paired['b6_lower_error_count']}/"
                f"{seeds['seed_count']}`."
            )
            base_config = seeds.get("base_config", seeds.get("source_config"))
            st.caption(
                f"Replication config: `{seeds['config']}` · base config: "
                f"`{base_config}` · seeds: {seeds['seeds']}  \n"
                f"Metrics: `{paths.m5_seed_replication_metrics_path}` · figure: "
                f"`{paths.m5_seed_replication_plot_path}`"
            )
            if paths.m5_seed_replication_plot_path.exists():
                st.image(
                    str(paths.m5_seed_replication_plot_path),
                    caption=str(paths.m5_seed_replication_plot_path),
                )
            else:
                st.caption(
                    "Optional figure missing: "
                    f"`{paths.m5_seed_replication_plot_path}`. The per-seed metrics "
                    "above remain available."
                )
        else:
            st.info(f"Metrics file missing: `{paths.m5_seed_replication_metrics_path}`")
            st.caption(
                "Prerequisite: the locked project environment and "
                "`configs/communication/m4_receiver_conditioned.yaml`. This command "
                "reruns every configured seed in memory; it does not require the M4 "
                "or cost-audit JSON files."
            )
            st.code(
                "uv run python scripts/evaluate_m5_seed_replication.py --config "
                "configs/communication/m5_seed_replication.yaml",
                language="bash",
            )

    if m4 or m5 or seeds:
        st.warning(
            "This does not prove B6 is generally superior. B6 uses receiver context; "
            "the audit charges expected bytes for that context but still does not "
            "simulate a radio protocol.",
            icon=":material/warning:",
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
