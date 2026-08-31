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

## M3 communication baseline suite

M3 replaces the oracle message with sender-local baselines and adds a frozen
world-model comparison:

```bash
uv run python scripts/evaluate_communication_baselines.py \
  --config configs/communication/m3_baselines.yaml
```

The suite evaluates only after an episode-level train/validation split:

| baseline | transmitted representation | default payload |
|---|---|---:|
| B0 | no message; receiver's causal local belief | 0 bytes |
| B1 | sender's seven raw observation floats | 28 bytes |
| B2 | sender-local four-float constant-velocity track | 16 bytes |
| B3 | frozen sender GRU latent (`z_i`) | 256 bytes |
| B4 | learned fixed bottleneck of seven latent floats | 28 bytes |

B1 and B2 use only the sender's observation history. B3 trains the M1-style
local GRU first, freezes it, and trains a receiver fusion head. B4 adds one
learned linear projection before the same kind of fusion head. Both learned
heads use the receiver's local context plus the sender message; ground-truth
next target position is an offline supervised label, never a transmitted input.

The default B4 width is seven floats, so B1 and B4 have equal payload cost. The
command writes `tracking_m3_trajectories.npz`, `m3_metrics.json`,
`m3_baselines.pt`, and `m3_communication_tradeoff.png`. Metrics report all-step
and sender-visible/receiver-blind MAE, message count, bytes per message, total
bytes, split visibility counts, and the exact training configuration. The
workbench Communication tab invokes this same service and shows the cost table,
figure, equal-cost flag, checkpoint path, and caveats.
