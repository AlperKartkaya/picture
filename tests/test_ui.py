import base64
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from predictive_comm.ui.services import WorkbenchPaths

M4_COMMAND = (
    "uv run python scripts/evaluate_learned_communication.py --config "
    "configs/communication/m4_receiver_conditioned.yaml"
)
M5_COST_COMMAND = (
    "uv run python scripts/evaluate_m5_cost.py --config "
    "configs/communication/m5_cost_audit.yaml"
)
M5_SEED_COMMAND = (
    "uv run python scripts/evaluate_m5_seed_replication.py --config "
    "configs/communication/m5_seed_replication.yaml"
)


def _workbench() -> AppTest:
    app_path = Path(__file__).parents[1] / "src" / "predictive_comm" / "ui" / "app.py"
    return AppTest.from_file(str(app_path))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def _write_test_png(path: Path) -> None:
    path.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "/x8AAusB9Wl2nKcAAAAASUVORK5CYII="
        )
    )


def _m4_metrics() -> dict:
    return {
        "config": "configs/communication/m4_receiver_conditioned.yaml",
        "seed": 0,
        "episodes": 128,
        "validation_start": 96,
        "trajectory_path": "experiments/artifacts/tracking_m4_trajectories.npz",
        "baselines": [
            {
                "name": "B4 fixed learned bottleneck",
                "complementary_position_mae": 0.0269,
                "bytes_per_evaluated_step": 28.0,
                "complementary_steps": 119,
            },
            {
                "name": "B6 receiver-conditioned learned message",
                "complementary_position_mae": 0.0203,
                "bytes_per_evaluated_step": 28.0,
                "complementary_steps": 119,
            },
        ],
    }


def _m5_cost_metrics() -> dict:
    return {
        "config": "configs/communication/m5_cost_audit.yaml",
        "source_metrics_path": "experiments/artifacts/m4_metrics.json",
        "context_refresh_frequency": 1.0,
        "rows": [
            {
                "name": "B4 fixed learned bottleneck",
                "measured_payload_bytes_per_step": 28.0,
                "context_bytes_per_step": 0.0,
                "effective_bytes_per_step": 28.0,
                "complementary_position_mae": 0.0269,
            },
            {
                "name": "B6 receiver-conditioned learned message",
                "measured_payload_bytes_per_step": 28.0,
                "context_bytes_per_step": 36.0,
                "effective_bytes_per_step": 64.0,
                "complementary_position_mae": 0.0203,
            },
        ],
    }


def _m5_seed_metrics() -> dict:
    return {
        "config": "configs/communication/m5_seed_replication.yaml",
        "base_config": "configs/communication/m4_receiver_conditioned.yaml",
        "seeds": [0, 1],
        "seed_count": 2,
        "paired_b4_b6": {
            "difference_definition": "B6 focused MAE - B4 focused MAE",
            "per_seed": [
                {
                    "seed": 0,
                    "b4_focused_mae": 0.0269,
                    "b6_focused_mae": 0.0203,
                    "difference_b6_minus_b4": -0.0066,
                },
                {
                    "seed": 1,
                    "b4_focused_mae": 0.0386,
                    "b6_focused_mae": 0.0238,
                    "difference_b6_minus_b4": -0.0148,
                },
            ],
            "difference": {"mean": -0.0107},
            "b6_lower_error_count": 2,
        },
    }


def _recorded_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(WorkbenchPaths, "artifact_dir", property(lambda self: tmp_path))
    result = _workbench().run(timeout=30)
    return result.sidebar.radio[0].set_value("Recorded evidence").run(timeout=30)


def test_workbench_opens_on_one_explainable_transition() -> None:
    result = _workbench().run(timeout=30)

    assert not result.exception
    assert result.sidebar.radio[0].options == [
        "Understand one step",
        "Run the basics",
        "Recorded evidence",
    ]
    assert result.sidebar.radio[0].value == "Understand one step"
    subheaders = [heading.value for heading in result.subheader]
    assert "1. The world state" in subheaders
    assert "2. What the agents receive" in subheaders
    assert "3. What the receiver must predict" in subheaders
    assert "4. What communication changes" in subheaders
    assert any(
        "sender can see the target while the receiver cannot" in block.value
        for block in result.markdown
    )


def test_run_basics_exposes_only_the_learning_prerequisites() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Run the basics").run(timeout=30)

    assert not result.exception
    button_labels = [button.label for button in result.button]
    assert button_labels == [
        "Run simulator smoke test",
        "Generate teaching trajectories",
        "Train the small GRU",
        "Render HTML + PDF book",
    ]
    markdown = [block.value for block in result.markdown]
    captions = [block.value for block in result.caption]
    assert any("1. Check the simulator contract" in value for value in markdown)
    assert any("4. Rebuild the descriptive book" in value for value in markdown)
    assert any("configs/tracking.yaml" in value for value in captions)
    assert any("tracking_trajectories.npz" in value for value in captions)
    assert any("m1_metrics.json" in value for value in captions)


def test_recorded_evidence_keeps_advanced_results_read_only() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Recorded evidence").run(timeout=30)

    assert not result.exception
    subheaders = [heading.value for heading in result.subheader]
    assert "What has actually been run" in subheaders
    assert "Receiver-conditioned and context-cost evidence" in subheaders
    markdown = [block.value for block in result.markdown]
    captions = [block.value for block in result.caption]
    assert any("does not prove" in value for value in markdown)
    assert any("Prediction target" in value for value in markdown)
    assert any("sender-visible / receiver-blind" in value for value in markdown)
    assert any("m4_metrics.json" in value for value in captions)
    assert any("tracking_m4_trajectories.npz" in value for value in captions)
    assert any("m5_seed_replication.json" in value for value in captions)
    assert not any(button.label.startswith("Run M") for button in result.button)
    assert any(button.label == "Download PDF" for button in result.download_button)


def test_missing_teaching_example_can_be_generated_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(WorkbenchPaths, "artifact_dir", property(lambda self: tmp_path))
    result = _workbench().run(timeout=30)
    assert not result.exception
    assert any("not the M1" in error.value for error in result.error)
    result = result.button[0].click().run(timeout=30)
    assert not result.exception
    assert not result.error
    assert (tmp_path / "tracking_m2_trajectories.npz").is_file()
    assert (tmp_path / "m2_metrics.json").is_file()
    assert not (tmp_path / "tracking_trajectories.npz").exists()
    assert any(h.value == "1. The world state" for h in result.subheader)


def test_missing_evidence_names_the_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(WorkbenchPaths, "artifact_dir", property(lambda self: tmp_path))
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Recorded evidence").run(timeout=30)
    assert not result.exception
    assert any("m4_metrics.json" in caption.value for caption in result.caption)
    assert any("unavailable" in warning.value for warning in result.warning)


def test_recorded_evidence_renders_m4_without_m5_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(tmp_path / "m4_metrics.json", _m4_metrics())
    _write_test_png(tmp_path / "m4_communication_tradeoff.png")

    result = _recorded_evidence(tmp_path, monkeypatch)

    assert not result.exception
    assert any(
        "Equal-payload learned-message comparison" in expander.label
        for expander in result.expander
    )
    assert len(result.image) == 1
    assert any(
        "m4_communication_tradeoff.png" in caption.value for caption in result.caption
    )
    code = [block.value for block in result.code]
    assert M5_COST_COMMAND in code
    assert M5_SEED_COMMAND in code


def test_recorded_evidence_renders_cost_audit_without_m4_or_seed_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(tmp_path / "m5_cost_audit.json", _m5_cost_metrics())

    result = _recorded_evidence(tmp_path, monkeypatch)

    assert not result.exception
    assert any(
        "Receiver-context cost audit" in expander.label for expander in result.expander
    )
    assert any("m4_metrics.json" in caption.value for caption in result.caption)
    code = [block.value for block in result.code]
    assert M4_COMMAND in code
    assert M5_SEED_COMMAND in code


def test_recorded_evidence_renders_seed_replication_without_other_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(tmp_path / "m5_seed_replication.json", _m5_seed_metrics())
    _write_test_png(tmp_path / "m5_seed_replication.png")

    result = _recorded_evidence(tmp_path, monkeypatch)

    assert not result.exception
    assert any(
        "Repeated-seed comparison" in expander.label for expander in result.expander
    )
    assert len(result.image) == 1
    assert any("m5_seed_replication.png" in caption.value for caption in result.caption)
    code = [block.value for block in result.code]
    assert M4_COMMAND in code
    assert M5_COST_COMMAND in code


def test_recorded_evidence_empty_directory_shows_every_reproduction_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _recorded_evidence(tmp_path, monkeypatch)

    assert not result.exception
    code = [block.value for block in result.code]
    assert code.count(M4_COMMAND) == 1
    assert code.count(M5_COST_COMMAND) == 1
    assert code.count(M5_SEED_COMMAND) == 1
    captions = [block.value for block in result.caption]
    assert any(
        "requires `experiments/artifacts/m4_metrics.json`" in value
        for value in captions
    )
