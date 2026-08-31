from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_workbench_renders_without_exceptions() -> None:
    app_path = Path(__file__).parents[1] / "src" / "predictive_comm" / "ui" / "app.py"
    result = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not result.exception
    assert len(result.tabs) == 6
    assert [tab.label for tab in result.tabs] == [
        "Dashboard",
        "Simulation",
        "Data & model",
        "Communication",
        "Pipeline",
        "Docs",
    ]
    assert any(button.label == "Run M3 baseline suite" for button in result.button)
    assert any(
        button.label == "Run M4 learned communication" for button in result.button
    )
    assert any(button.label == "Run M2 comparison" for button in result.button)
