# Experiment registry and artifacts

`registry.csv` is the durable index for reproducible runs. Record the git commit,
configuration, environment, seed, model, and notes for each result. Generated
arrays, checkpoints, and figures belong under `experiments/artifacts/` and are
ignored by Git; do not commit large artifacts by accident.

## M1 smoke commands

```bash
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
```

The default run writes `tracking_trajectories.npz`, `gru_world_model.pt`, and
`gru_rollout.png`. These files are disposable outputs; the checked-in scripts,
configs, and lab-notebook entry are the reproducible record.

The local developer workbench writes the same artifacts plus `m1_metrics.json`,
which powers the dashboard's loss chart and run summary. Launch it with
`uv run predictive-comm-ui`; the generated files remain ignored by Git.

## M2 communication-need comparison

M2 isolates the information gap before introducing a learned communicator:

```bash
uv run python scripts/evaluate_communication.py \
  --config configs/communication/m2_structured.yaml
```

The default configuration uses a `sensor_range` of `0.6` to create
sender-visible/receiver-blind transitions. B0 keeps the receiver's last local
target position and sends zero payload. B2 sends an ideal structured track
(`[target_x, target_y, target_velocity_x, target_velocity_y]`) at 16 bytes per
transition and therefore reads diagnostic ground truth. It is an explicit
upper bound, not a deployable sensor or a learned policy.

The command writes `tracking_m2_trajectories.npz`, `m2_metrics.json`, and
`m2_communication_tradeoff.png`. The workbench Communication tab calls the same
project-owned evaluation path and displays these artifacts, visibility counts,
and the complementary-case prediction gap.
