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

## Run the basics

Only prerequisite actions are shown:

- simulator smoke test;
- teaching trajectory generation from `configs/tracking.yaml`;
- GRU training from `configs/world_model/gru.yaml`;
- fresh HTML and PDF book rendering.

The UI does not invent alternate defaults. Malformed configs and service errors
remain visible. Full communication reruns use their reproducible CLI scripts.

## Recorded evidence

This view reads existing JSON/PNG/PDF artifacts without regenerating them. The
transparent information-gap comparison comes before learned-message results.
Receiver-conditioned records retain their context, expected-byte, and
descriptive-seed caveats.

## Boundary

A successful UI action is software evidence for the same function or command.
It does not prove physical vehicle behavior, hardware-in-the-loop integration,
live radio behavior, deployment readiness, statistical significance, or broad
generalization.
