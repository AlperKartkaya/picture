import errno
import json
import re
import xml.etree.ElementTree as ET
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from predictive_comm.demo import launcher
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
    index = (ROOT / "demo/replay.html").read_text()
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


def test_vehicle_story_shell_keeps_concept_and_evidence_separate() -> None:
    index = (ROOT / "demo/index.html").read_text()
    script = (ROOT / "demo/story.js").read_text()
    assert 'href="replay.html"' in index
    assert "CONCEPT SCENE · NOT TRAINED DRIVING" in index
    assert 'type="importmap"' in index
    assert "./vendor/three/three.module.js" in index
    for control in (
        "world",
        "timeline",
        "play",
        "restart",
        "next",
        "chapters",
        "communication",
        "explore",
        "fullscreen",
        "error",
    ):
        assert f'id="{control}"' in index
    assert 'aria-live="polite"' in index
    assert "prefers-reduced-motion" in script
    assert "webglcontextlost" in script
    assert "app.js" not in index
    assert (ROOT / "demo/vendor/three/LICENSE").is_file()
    assert (ROOT / "demo/vendor/three/three.core.js").is_file()


def test_story_dark_controls_resolve_local_icons_and_preserve_labels() -> None:
    index = (ROOT / "demo/index.html").read_text()
    script = (ROOT / "demo/story.js").read_text()
    css = (ROOT / "demo/story.css").read_text()
    sprite = ET.parse(ROOT / "demo/vendor/lucide/sprite.svg")
    symbols = {symbol.attrib["id"] for symbol in sprite.getroot()}
    assert set(re.findall(r"sprite\.svg#([a-z0-9-]+)", index)) <= symbols
    assert {"play", "pause", "minimize", "maximize", "scan-eye"} <= symbols
    assert "color-scheme: dark" in css
    assert "min-height: 44px" in css
    assert ":focus-visible" in css
    assert "prefers-reduced-motion" in css
    assert "firstChild.textContent" not in script
    assert "$('play').textContent" not in script
    assert "requestFullscreen" in script and "fullscreenchange" in script
    assert "RoomEnvironment" in script and "pmrem.dispose()" in script
    license_text = (ROOT / "demo/vendor/lucide/LICENSE").read_text()
    assert "ISC License" in license_text and "Cole Bemis" in license_text


@pytest.mark.parametrize("busy", [False, True])
def test_demo_launcher_uses_bound_port_and_does_not_kill_other_servers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], busy: bool
) -> None:
    servers = []
    attempts = []
    timer = Mock()
    monkeypatch.setattr(launcher.threading, "Timer", timer)
    with ThreadingHTTPServer(("127.0.0.1", 0), SimpleHTTPRequestHandler) as occupied:

        def bind(address, handler):
            attempts.append(address)
            if busy and len(attempts) == 1:
                return ThreadingHTTPServer(occupied.server_address, handler)
            server = ThreadingHTTPServer((address[0], 0), handler)
            server.serve_forever = Mock(side_effect=KeyboardInterrupt)
            servers.append(server)
            return server

        monkeypatch.setattr(launcher, "ThreadingHTTPServer", bind)
        launcher.main()
        assert occupied.socket.fileno() >= 0

    assert attempts == [("127.0.0.1", 8765)] + ([("127.0.0.1", 0)] if busy else [])
    url = f"http://127.0.0.1:{servers[0].server_port}"
    assert url in capsys.readouterr().out
    assert timer.call_args.kwargs["args"] == (url,)
    assert servers[0].socket.fileno() == -1


def test_demo_launcher_does_not_hide_other_bind_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bind = Mock(side_effect=OSError(errno.EACCES, "Permission denied"))
    monkeypatch.setattr(launcher, "ThreadingHTTPServer", bind)
    with pytest.raises(OSError) as error:
        launcher.main()
    assert error.value.errno == errno.EACCES
    assert bind.call_count == 1


def test_short_story_has_accessible_local_view_controls() -> None:
    index = (ROOT / "demo/index.html").read_text()
    script = (ROOT / "demo/story.js").read_text()
    assert 'max="18"' in index
    assert '<span class="duration">00:18</span>' in index
    for agent in ("a", "b"):
        assert f'<button id="label-{agent}"' in index
        assert f"inspectVehicle('{agent}')" in script
    assert 'id="return-view"' in index
    assert "event.code === 'Escape' && state.inspection" in script
    assert "distance > 6" in script
    assert "applyVehicleInspection(frame)" in script
    assert "new THREE.MeshStandardMaterial({ color: 0x681f20" in script
    assert "toneMapped: false" in script
    assert "car.userData.brakeGlow.intensity = braking ? 5 : 0" in script
    assert "ILLUSTRATED STOP · NOT MODEL CONTROL" in script
    assert "!frame.illustratedEnding" in script
    assert 'id="label-shared"' in index
    assert "sharedPedestrianEstimate(frame, agent)" in script
    assert "TRAFFIC_SIGNAL_YAW.a" in script
    assert "TRAFFIC_SIGNAL_YAW.b" in script
    assert "inspectionAgent(frame, state)" in script
    assert "trafficPresentation(sourceFrame)" in script
    assert "const blocker = frame.blocker || BLOCKER" in script
    assert "[van, frame.brakingVan]" in script
    assert "state.playing = false; state.dirty = true" in script
    assert "remoteRing.renderOrder = 20" in script
    assert "Technical details & recorded values" in index
