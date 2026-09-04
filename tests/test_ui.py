from pathlib import Path

from streamlit.testing.v1 import AppTest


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
    assert any("configs/tracking.yaml" in block.value for block in result.code)


def test_recorded_evidence_keeps_advanced_results_read_only() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Recorded evidence").run(timeout=30)

    assert not result.exception
    subheaders = [heading.value for heading in result.subheader]
    assert "What has actually been run" in subheaders
    assert "Receiver-conditioned and context-cost evidence" in subheaders
    assert any("does not prove" in block.value for block in result.markdown)
    assert not any(button.label.startswith("Run M") for button in result.button)
    assert any(button.label == "Download PDF" for button in result.download_button)
