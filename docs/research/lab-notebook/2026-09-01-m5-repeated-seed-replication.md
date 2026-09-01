# M5 repeated-seed replication

**Date:** 2026-09-01

## Question

Does the lower focused prediction error observed for B6 relative to B4 persist
when the same task and training protocol use different deterministic seeds?

## Hypothesis

B6's receiver-conditioned message will remain lower-error than B4 on most, but
not necessarily all, seeds. The cost interpretation should remain explicit:
fresh receiver context is included as expected bytes, not silently treated as
free.

## Change

Added `evaluation/m5_replication.py`, a CLI/config pair, a workbench Stage 5
action, a paired-variability figure, and descriptive evidence tables. The
replication reuses the M4 evaluator and M5 accounting function. It does not add
a model, channel, optimizer, gate, or per-seed checkpoint family.

## Experiment

Ran `configs/communication/m5_seed_replication.yaml` with seeds `0, 1, 2, 3,
4`, 128 episodes, 32 transitions, `sensor_range=0.6`, the M4 episode split,
and the configured training schedule. Context refresh frequency was `1.0` and
the context values were charged at four bytes each.

## Result

- B6 was lower than B4 on **5/5** paired seeds.
- Paired focused MAE difference (`B6 - B4`): mean `-0.008381`, sample SD
  `0.004386`, range `[-0.014730, -0.003478]`.
- B4 effective cost remained 28 bytes/step; B6 effective cost remained 64
  bytes/step under the M5 accounting scenario.
- B6 focused MAE mean was `0.027834` (sample SD `0.006459`).
- The normal/zero/shuffled B6 focused MAE means were `0.027834`, `0.276394`,
  and `0.517272`, respectively.

Artifacts:

```text
experiments/artifacts/m5_seed_replication.json
experiments/artifacts/m5_seed_replication.png
```

## Interpretation

The observed B6 improvement is consistent across these five seeds on this
small deterministic fixture. It is still not a significance test, a broad
generalization result, or a complete communication-efficiency claim: B6 costs
more under the explicit receiver-context accounting than B4.

## Next question

Should the project measure a different concrete resource (headers, serialization
or context staleness) before adding adaptive communication, or should it first
repeat this same protocol on another held-out dynamics/task condition?
