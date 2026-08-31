# 2026-08-31 — M4 receiver-conditioned communication

## Question

At the M3 equal-cost point, does conditioning a learned message on the
receiver's current context improve prediction, and can we demonstrate that the
receiver actually uses the message?

## Hypothesis

A receiver-conditioned projection may allocate its seven transmitted floats to
information missing from the receiver rather than reproducing the sender's
entire latent. An explicit innovation should provide a lower-cost interpretable
reference.

## Change

Added `evaluate_m4_learned_communication`, B5/B6 metrics and checkpoints, a
deterministic shuffle/zero ablation, a dedicated CLI/config, workbench controls,
tests, ADR 0006, and the M4 trade-off figure. The M1 GRU is restored from the
M3 path and frozen. B6's projection sees `[sender latent: 64, receiver context:
9]` and emits seven floats; its receiver head sees `[receiver context: 9,
message: 7]` and predicts `[next target x, next target y]`.

## Experiment

```text
config: configs/communication/m4_receiver_conditioned.yaml
seed: 0
episodes: 128
horizon: 32
sensor_range: 0.6
episode split: 75% train / 25% validation
world model: 20 epochs, latent width 64, frozen before B6 training
communication head: 250 epochs, learning rate 0.003, complementary weight 8
```

## Result

The held-out split contained 119 sender-visible/receiver-blind transitions:

| baseline | sender-only MAE | bytes/step |
|---|---:|---:|
| B0 no communication | 0.3195 | 0 |
| B1 raw observation sharing | 0.0275 | 28 |
| B2 sender structured state | 0.0275 | 16 |
| B3 full world representation | 0.0274 | 256 |
| B4 fixed learned bottleneck | 0.0269 | 28 |
| B5 explicit innovation/residual | 0.0275 | 8 |
| B6 receiver-conditioned learned message | **0.0203** | 28 |

For B6, normal/zero/shuffled message complementary MAE was `0.0203 / 0.2725 /
0.5260`. The all-step values were `0.1715 / 0.4246 / 0.3360`. These ablations
are evidence that the trained head uses message content, not just context, in
this run. They do not establish robustness or generalization beyond the one
seed and fixture.

## Interpretation

B6 is a useful equal-byte comparison to B4 and is lower-error in this run, but
the gain should be treated as a hypothesis for repeated seeds. B5 reaches the
same causal sender-track estimate as B1/B2 at only eight bytes, showing again
that an explicit representation can be competitive. Both B5 and B6 receive
simulator-side receiver context for free; that optimistic side-information
assumption is the key boundary to charge in M5.

## Next question

Which resource should be charged first—receiver-context side information,
message frequency, precision, latency, or airtime—and does a send/no-send policy
remain useful after that accounting is explicit?
