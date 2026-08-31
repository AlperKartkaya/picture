# 2026-08-31 — M2 structured baseline

## Question

Does the controlled tracking task contain information that improves a receiver's
future-state prediction when its local sensor is blind?

## Hypothesis

With a narrow sensor range, there will be sender-visible/receiver-blind steps.
An ideal structured target track should reduce the receiver's one-step target
position error relative to a causal no-communication belief.

## Change

Added `evaluate_structured_communication` and the Communication tab to the local
workbench. The evaluator compares B0 (last locally observed target position,
stationary fallback) with B2 (diagnostic target position plus velocity, four
`float32` values). Added a reproducible M2 config, CLI, tests, plot, ADR, and
book explanation.

## Experiment

```text
config: configs/communication/m2_structured.yaml
seed: 0
episodes: 128
horizon: 32
sensor_range: 0.6
```

## Result

The run produced 496 sender-visible/receiver-blind transitions. On that focused
subset, B0 target-position MAE was `0.323107` and B2 MAE was `0.000000`. B0
used 0 payload bytes; B2 used 16 bytes per evaluated transition. The complete
JSON and plot are written to `experiments/artifacts/` when the command runs; a
small checked-in copy of the plot is kept under `docs/book/figures/` for the
rendered book.

## Interpretation

The task has a measurable receiver blind spot, so it is now meaningful to ask
what a communicator should send. B2 is an oracle upper bound because it reads
diagnostic ground truth; this result does not show that a learned latent message
beats structured communication.

## Next question

Can a sender-side structured track derived only from local observations approach
this upper bound, and how does a learned message compare at equal measured cost?
