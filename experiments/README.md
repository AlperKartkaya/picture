# Experiment registry and artifacts

`registry.csv` is the durable index for reproducible runs. Record the git commit,
configuration, environment, seed, model, and notes for each result. Generated
arrays, checkpoints, and figures belong under `experiments/artifacts/` and are
ignored by Git; do not commit large artifacts by accident.

## M1 local predictor

```bash
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
```

The default run writes `tracking_trajectories.npz`, `gru_world_model.pt`, and
`gru_rollout.png`. These are disposable outputs; the checked-in scripts,
configs, tests, and lab-notebook entry are the reproducible record.

The workbench's **Run pipeline** view exposes the same bounded actions. Its
**Inspect evidence** view shows the resulting `m1_metrics.json`, loss summary,
rollout figure, and exact input/output paths.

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
transition and therefore reads diagnostic ground truth. It is an explicit upper
bound, not a deployable sensor or a learned policy.

The command writes `tracking_m2_trajectories.npz`, `m2_metrics.json`, and
`m2_communication_tradeoff.png`. The historical M2 action in **Run pipeline**
calls the same project-owned evaluation path; **Inspect evidence** displays
these artifacts, visibility counts, and the focused prediction gap.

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
historical M3 action in **Run pipeline** invokes this service; **Inspect evidence**
shows the cost table, figure, equal-cost flag, checkpoint path, and caveats.

## M4 receiver-conditioned communication

M4 is the active communication comparison:

```bash
uv run python scripts/evaluate_learned_communication.py \
  --config configs/communication/m4_receiver_conditioned.yaml
```

It retains B0--B4, adds B5 (an explicit two-float innovation/residual), and
trains B6 (a learned receiver-conditioned message) while the local GRU is
frozen. B6 defaults to seven `float32` values, so its 28-byte payload matches
B4 exactly. The evaluator also records normal, zero-message, and shuffled-message
B6 interventions.

M4 writes `m4_metrics.json`, `m4_receiver_conditioned.pt`,
`tracking_m4_trajectories.npz`, and `m4_communication_tradeoff.png`. The
workbench's **Run pipeline** view calls this service. **Inspect evidence**
explains the target, metric, held-out split, focused subset, receiver-context
caveat, and exact artifact contents. Generated artifacts remain ignored by Git;
the config, source, tests, and freshly rendered book are the durable record.

## M5 receiver-context cost audit

M5 makes one previously free M4 assumption explicit: B5 and B6 need receiver
context when composing their messages. It reuses the M4 metrics artifact and
changes only the cost table. The default audit assumes one fresh context
exchange per evaluated step:

- B5 needs 2 float32 context values (8 additional bytes), so 16 effective
  bytes/step instead of its 8-byte measured message.
- B6 needs 9 float32 context values (36 additional bytes), so 64 effective
  bytes/step instead of its 28-byte measured message.
- B0–B4 remain unchanged in this audit.

Run it with:

    uv run python scripts/evaluate_m5_cost.py \
      --config configs/communication/m5_cost_audit.yaml

The source is `experiments/artifacts/m4_metrics.json`; the output is
`experiments/artifacts/m5_cost_audit.json`. The JSON records the context
frequency, dimensions, measured and effective costs, inherited MAE, source
commit, and assumptions. This is expected-byte accounting, not a packet trace:
headers, serialization, airtime, latency, packet loss, energy, and stale context
are still unmeasured.

## M5 repeated-seed replication

Before adding another resource model, M5 repeats the unchanged M4/M5 protocol
for five seeds:

    uv run python scripts/evaluate_m5_seed_replication.py \
      --config configs/communication/m5_seed_replication.yaml

The study writes `m5_seed_replication.json` and `m5_seed_replication.png`.
The JSON keeps each seed's focused/all-step errors and effective costs, then
reports descriptive mean, sample standard deviation, minimum, and maximum.
The paired quantity is `B6 focused MAE - B4 focused MAE`; negative means B6 is
lower on that seed. The default run found B6 lower on all five seeds, with mean
difference `-0.0084` and sample standard deviation `0.0044`. This is a
stability check, not a significance test or a generalization claim. The
workbench exposes the same seed range and refresh-frequency controls.
