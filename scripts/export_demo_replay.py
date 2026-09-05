"""Export the artifact-backed static replay used by the interactive demo."""

from pathlib import Path

from predictive_comm.demo import write_replay

ROOT = Path(__file__).parents[1]

hidden = write_replay(
    ROOT / "demo/data/hidden-motion.json",
    trajectory_path=ROOT / "experiments/artifacts/tracking_m4_trajectories.npz",
    checkpoint_path=ROOT / "experiments/artifacts/m4_receiver_conditioned.pt",
    metrics_path=ROOT / "experiments/artifacts/m4_metrics.json",
    episode=102,
)
print(
    f"exported {len(hidden['frames'])} synchronized frames to "
    f"{ROOT / 'demo/data/hidden-motion.json'}"
)

redundant = write_replay(
    ROOT / "demo/data/receiver-already-sees.json",
    scenario_id="receiver_already_sees",
    trajectory_path=ROOT / "experiments/artifacts/tracking_m4_trajectories.npz",
    checkpoint_path=ROOT / "experiments/artifacts/m4_receiver_conditioned.pt",
    metrics_path=ROOT / "experiments/artifacts/m4_metrics.json",
    episode=123,
)
print(
    f"exported {len(redundant['frames'])} synchronized frames to "
    f"{ROOT / 'demo/data/receiver-already-sees.json'}"
)
