import json
from pathlib import Path

import numpy as np
import pytest

from predictive_comm.demo.launcher import demo_directory
from predictive_comm.demo.replay import write_replay

ROOT = Path(__file__).parents[1]
TRAJECTORY = ROOT / "experiments/artifacts/tracking_m4_trajectories.npz"
CHECKPOINT = ROOT / "experiments/artifacts/m4_receiver_conditioned.pt"
METRICS = ROOT / "experiments/artifacts/m4_metrics.json"


def _replay() -> dict:
    return json.loads((ROOT / "demo/data/hidden-motion.json").read_text())


def _receiver_visible_replay() -> dict:
    return json.loads((ROOT / "demo/data/receiver-already-sees.json").read_text())


def test_hidden_motion_replay_uses_real_synchronized_artifacts() -> None:
    replay = _replay()

    assert replay["schema"] == "predictive-comm-replay/v1"
    assert replay["metadata"]["scenario"] == "Hidden motion"
    assert replay["metadata"]["episode"] == 102
    assert replay["world"] == {"limit": 2.0, "sensor_range": 0.6}
    assert len(replay["frames"]) == 32
    assert len(replay["frames"][0]["agents"]["sender"]["world_state"]) == 64
    assert len(replay["frames"][0]["agents"]["receiver"]["world_state"]) == 64
    assert any(
        frame["agents"]["sender"]["visible"]
        and not frame["agents"]["receiver"]["visible"]
        for frame in replay["frames"]
    )

    method_ids = {method["id"] for method in replay["methods"]}
    assert method_ids == {
        "none",
        "raw",
        "structured",
        "full",
        "bottleneck",
        "innovation",
        "conditioned",
    }


def test_replay_errors_and_payloads_are_derived_not_decorative() -> None:
    replay = _replay()
    frame = replay["frames"][8]
    truth = np.asarray(frame["ground_truth"]["target_next"])
    learned = frame["methods"]["conditioned"]

    before = np.asarray(learned["receiver_prediction_before"])
    after = np.asarray(learned["receiver_prediction_after"])
    assert np.isclose(learned["error_before_mae"], np.mean(np.abs(before - truth)))
    assert np.isclose(learned["error_after_mae"], np.mean(np.abs(after - truth)))
    assert learned["message"]["payload_bytes"] == 28
    assert len(learned["message"]["values"]) == 7
    assert "semantic_probes" not in replay
    assert "uncertainty" not in learned


def test_receiver_already_sees_replay_exposes_an_honest_failure_case() -> None:
    replay = _receiver_visible_replay()

    assert replay["schema"] == "predictive-comm-replay/v1"
    assert replay["metadata"]["scenario"] == "Receiver already sees"
    assert replay["metadata"]["episode"] == 123
    assert len(replay["frames"]) == 20
    assert all(not frame["agents"]["sender"]["visible"] for frame in replay["frames"])

    receiver_visible = [
        frame for frame in replay["frames"] if frame["agents"]["receiver"]["visible"]
    ]
    assert len(receiver_visible) == 16
    assert receiver_visible[0]["tick"] == 4
    assert receiver_visible[0]["source_tick"] == 16
    assert (
        sum(
            frame["methods"]["conditioned"]["improvement_mae"] < 0
            for frame in receiver_visible
        )
        == 10
    )


@pytest.mark.skipif(
    not all(path.exists() for path in (TRAJECTORY, CHECKPOINT, METRICS)),
    reason="source experiment artifacts are intentionally not committed",
)
def test_local_artifacts_reproduce_static_frontend_data(tmp_path: Path) -> None:
    output = tmp_path / "hidden-motion.json"
    replay = write_replay(
        output,
        trajectory_path=TRAJECTORY,
        checkpoint_path=CHECKPOINT,
        metrics_path=METRICS,
        episode=102,
    )

    assert output.exists()
    assert json.loads(output.read_text())["schema"] == replay["schema"]
    assert replay["frames"] == _replay()["frames"]

    receiver_output = tmp_path / "receiver-already-sees.json"
    receiver_replay = write_replay(
        receiver_output,
        scenario_id="receiver_already_sees",
        trajectory_path=TRAJECTORY,
        checkpoint_path=CHECKPOINT,
        metrics_path=METRICS,
        episode=123,
    )

    assert receiver_output.exists()
    assert receiver_replay["frames"] == _receiver_visible_replay()["frames"]


def test_demo_shell_is_world_first_and_not_a_dashboard() -> None:
    index = (ROOT / "demo/index.html").read_text()
    script = (ROOT / "demo/app.js").read_text()

    assert 'id="world"' in index
    assert 'id="timeline"' in index
    assert 'id="outcome-track"' in index
    assert 'id="reference"' in index
    assert 'id="causal-trace"' in index
    assert 'value="receiver-already-sees"' in index
    assert '"receiver-already-sees": "data/receiver-already-sees.json"' in script
    assert "Communication can hurt" in script
    assert "scenarioOutcomeSummary" in script
    assert "state.reference" in script
    assert "dashboard" not in index.lower()
    assert "M1" not in index
    assert "M2" not in index
    assert "M3" not in index


def test_demo_launcher_resolves_static_experience() -> None:
    directory = demo_directory()

    assert directory == ROOT / "demo"
    assert (directory / "data/hidden-motion.json").is_file()
    assert (directory / "data/receiver-already-sees.json").is_file()
