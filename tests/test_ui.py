from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from predictive_comm.ui.services import WorkbenchPaths


def _workbench() -> AppTest:
    app_path = Path(__file__).parents[1] / "src" / "predictive_comm" / "ui" / "app.py"
    return AppTest.from_file(str(app_path))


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
