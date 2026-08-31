# 2026-08-31 — M3 communication baseline suite

## Question

At a fixed partial-observation task, how do sender-local raw/structured
messages compare with a full learned predictive state and an equal-cost learned
bottleneck?

## Hypothesis

A sender-local structured track should approach the M2 oracle at lower cost than
raw observation sharing. A learned projection of the frozen local GRU may retain
enough predictive information to match the raw 28-byte payload without sending
the full 256-byte latent.

## Change

Added `evaluate_m3_baselines`, a reproducible M3 configuration and CLI, workbench
controls/artifacts, an M3 trade-off figure, tests, ADR 0005, and book sections.
B1 and B2 use causal sender histories. B3 and B4 train receiver fusion heads
after freezing the M1 GRU; B4 projects 64 latent floats to seven floats.

## Experiment

```text
config: configs/communication/m3_baselines.yaml
seed: 0
episodes: 128
horizon: 32
sensor_range: 0.6
episode split: 75% train / 25% validation
world model: 20 epochs, latent width 64
fusion heads: 250 epochs, complementary loss weight 8
```

## Result

The validation split contained 119 sender-visible/receiver-blind transitions.
Complementary target-position MAE was:

| baseline | MAE | bytes/step |
|---|---:|---:|
| B0 no communication | 0.3195 | 0 |
| B1 raw observation sharing | 0.0275 | 28 |
| B2 sender structured state | 0.0275 | 16 |
| B3 full world representation | 0.0274 | 256 |
| B4 fixed learned bottleneck | 0.0269 | 28 |

B1 and B2 match because they share the same sender-side causal estimator; B2
uses fewer bytes. B3's larger latent payload does not produce a visibly lower
focused error in this run. B4 is slightly lower than B3, but this is one
seed/configuration and is not a superiority claim. The complete metrics,
checkpoint, and plot are written under `experiments/artifacts/`; the book plot
is copied to `docs/book/figures/m3-communication-tradeoff.png`.

## Interpretation

The M2 information gap survives removal of the oracle: sender-local messages
substantially improve the receiver's blind-step prediction. The cost curve is
not monotonic in latent width, so the project should not equate “more latent
dimensions” with “more useful communication.” B1/B4 equal-cost comparison is
now available, but repeated seeds and stronger task variation are still needed.

## Next question

Can a sender-conditioned policy learn when a message is worth sending, or does a
simple event/error trigger explain the measured gain with less complexity?
