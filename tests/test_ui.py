from pathlib import Path

from streamlit.testing.v1 import AppTest


def _workbench() -> AppTest:
    app_path = Path(__file__).parents[1] / "src" / "predictive_comm" / "ui" / "app.py"
    return AppTest.from_file(str(app_path))


def test_workbench_opens_on_a_descriptive_overview() -> None:
    result = _workbench().run(timeout=30)

    assert not result.exception
    assert not result.tabs
    assert result.sidebar.radio[0].options == [
        "Overview",
        "Run pipeline",
        "Inspect evidence",
        "Read the book",
    ]
    assert result.sidebar.radio[0].value == "Overview"
    assert any(
        heading.value == "Current research question" for heading in result.subheader
    )
    assert any(
        "receiver predict the next target position" in block.value
        for block in result.markdown
    )


def test_run_pipeline_keeps_one_primary_path_and_historical_controls() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Run pipeline").run(timeout=30)

    assert not result.exception
    button_labels = [button.label for button in result.button]
    assert "Generate trajectories" in button_labels
    assert "Train M1 GRU" in button_labels
    assert any(
        button.label == "Run M4 learned communication" for button in result.button
    )
    assert any(button.label == "Run M5 cost audit" for button in result.button)
    assert any(button.label == "Run repeated-seed check" for button in result.button)
    assert any(button.label == "Run M3 baseline suite" for button in result.button)
    assert any(button.label == "Run M2 comparison" for button in result.button)


def test_evidence_view_explains_evaluation_and_artifact_whereabouts() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Inspect evidence").run(timeout=30)

    assert not result.exception
    subheaders = [heading.value for heading in result.subheader]
    assert "What is evaluated" in subheaders
    assert "M5 receiver-context cost audit" in subheaders
    assert "M5 repeated-seed replication" in subheaders
    assert "Where the evidence lives" in subheaders
    assert any(
        "sender-visible and receiver-blind" in block.value for block in result.markdown
    )
    assert len(result.dataframe) >= 2


def test_book_view_exposes_fresh_render_and_download_actions() -> None:
    result = _workbench().run(timeout=30)
    result = result.sidebar.radio[0].set_value("Read the book").run(timeout=30)

    assert not result.exception
    assert any(button.label == "Freshly render HTML + PDF" for button in result.button)
    assert any(button.label == "Download PDF" for button in result.download_button)
