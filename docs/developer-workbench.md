# Local developer workbench

Launch the local interface with:

```bash
uv run predictive-comm-workbench
```

The workbench is a developer operation and inspection surface over project-owned services
and local artifacts. It is not a second experiment implementation.

## Understand one step

This is the default view. It loads
`experiments/artifacts/tracking_m2_trajectories.npz` and selects one transition
where agent 0 sees the target and agent 1 does not.

The view shows:

1. diagnostic target position and velocity;
2. the exact seven-value observation received by each agent;
3. the two-value next-target-position prediction target;
4. B0's no-communication prediction;
5. B2's four-float ideal structured message;
6. payload bytes and mean absolute error;
7. the artifact, episode, step, and source functions.

B2 uses diagnostic ground truth. It is an oracle upper bound, not a deployable
sensor and not a learned message.

On a fresh checkout, this trajectory may be absent because raw experiment
artifacts are Git-ignored. The view offers **Generate the missing teaching
example**, which calls the existing M2 service with
`configs/communication/m2_structured.yaml`. It produces the trajectory, metrics,
and tradeoff figure, then opens the same trace. This is different from the M1
data-generation action below.

## Run the basics

Only prerequisite actions are shown:

- simulator smoke test;
- M1 training trajectory generation from `configs/tracking.yaml`;
- GRU training from `configs/world_model/gru.yaml`;
- fresh HTML and PDF book rendering.

The UI does not invent alternate defaults. Malformed configs and service errors
remain visible. Full communication reruns use their reproducible CLI scripts.

## Recorded evidence

This view reads existing JSON/PNG/PDF artifacts without regenerating them. The
transparent information-gap comparison comes before learned-message results.
Receiver-conditioned records retain their context, expected-byte, and
descriptive-seed caveats.

Each advanced section reads its own result file:

- **M4 learned-message comparison** reads `m4_metrics.json`: prediction errors,
  visibility subset, message payload, and the receiver-context assumption.
- **M5 context-cost audit** reads `m5_cost_audit.json`: the recorded prediction
  errors plus the assumed context charge. Reading the saved audit does not
  require the original M4 file; recreating it does.
- **M5 seed repetition** reads `m5_seed_replication.json`: paired differences
  across the seeds recorded in that file. It can be inspected without either
  of the other advanced result files.

These filenames are under `experiments/artifacts/`. Missing sections name their
expected path and show the exact existing terminal command and prerequisite.
They do not suppress sections whose files are available. Figures are optional
summaries of their associated result; a missing figure does not erase the
numerical evidence.

An available file is not proof that all local artifacts came from the same run.
Read each section's config, seed, source path, and evaluation scope before
comparing values. In particular, a saved cost audit can refer to an older M4
run even if another M4 metrics file has since replaced that path.

## Boundary

A successful UI action is software evidence for the same function or command.
It does not prove physical vehicle behavior, hardware-in-the-loop integration,
live radio behavior, deployment readiness, statistical significance, or broad
generalization.
