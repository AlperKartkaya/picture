# 2026-09-01 — M5 receiver-context cost audit

## Question

How does the M4 communication comparison change when the receiver context needed
by B5 and B6 is assigned an explicit byte cost instead of treated as free?

## Hypothesis

Charging receiver context will leave every prediction unchanged but will change
the communication-cost ranking. In particular, B6's 28-byte message may no
longer be equal-cost with B4 once its nine-value context is refreshed.

## Change

Added a pure M5 accounting function, config, CLI, workbench action, evidence
table, unit/service/UI tests, and book explanation. The audit reads the recorded
M4 JSON and writes a separate M5 JSON; it does not retrain a model or overwrite
M4 evidence.

## Experiment

```text
source: experiments/artifacts/m4_metrics.json
config: configs/communication/m5_cost_audit.yaml
context_refresh_frequency: 1.0
float_bytes: 4
evaluated_steps: 1024
focused_sender_visible_receiver_blind_steps: 119
output: experiments/artifacts/m5_cost_audit.json
```

B5 requires two receiver-context floats and B6 requires nine. The default
scenario charges one fresh context exchange per evaluated transition. B0–B4 do
not require this sender-conditioning context and retain their recorded M4
payload costs.

## Result

| baseline | measured bytes/step | context bytes/step | effective bytes/step | focused MAE inherited from M4 |
|---|---:|---:|---:|---:|
| B4 fixed bottleneck | 28 | 0 | 28 | 0.0269 |
| B5 innovation | 8 | 8 | 16 | 0.0275 |
| B6 learned receiver-conditioned | 28 | 36 | 64 | 0.0203 |

## Interpretation

The M4 B4/B6 comparison is equal only under measured-message accounting. With a
fresh context exchange every step, B6 still has lower focused error in this one
run but costs 64 effective bytes per step rather than 28. B5 remains an
interpretable 16-byte effective alternative under the same assumption. No
prediction changed; only the named resource assumption changed.

This is expected-byte accounting, not a captured packet trace. It excludes
headers, serialization, airtime, latency, packet loss, energy, stale context,
and send/no-send behavior. It is also still one seed on a deterministic vector
fixture.

## Next question

Should the next bounded experiment test repeated seeds for the existing M4/M5
comparison, or measure a second resource such as message frequency? Do not add
a gate or quantizer until that choice is justified.
