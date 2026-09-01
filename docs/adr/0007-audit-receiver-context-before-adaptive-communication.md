# ADR 0007: audit receiver-context cost before adaptive communication

## Context

M4 isolated receiver conditioning by treating the context supplied to B5/B6 as
free simulator-side information. That made the representation experiment
interpretable, but it left the communication-cost comparison incomplete. Adding
a gate, quantizer, packet-loss model, or latency model now would mix several
resource hypotheses before this known omission was measured.

## Decision

M5 will reuse the recorded M4 metrics and add a separate expected-byte audit.
B5 is charged two float32 receiver-context values; B6 is charged nine. The
default refresh frequency is 1.0, one fresh context exchange per evaluated
transition. A frequency of zero reproduces M4's free-context accounting.

The audit does not retrain, overwrite M4 metrics, or claim to reproduce network
packets. It writes experiments/artifacts/m5_cost_audit.json with source
provenance, context dimensions, refresh frequency, measured payload, effective
cost, and inherited prediction errors.

## Alternatives

- Add a learned send/no-send gate: deferred until the relevant cost is grounded.
- Simulate packet loss or latency: deferred because neither is yet established
  as the limiting resource.
- Fold context cost into M4 metrics: rejected because it would obscure the
  original representation experiment and make provenance less clear.
- Treat receiver context as permanently shared state: represented by refresh
  frequency 0.0, but not selected as the default assumption.

## Consequences

At the default frequency, B5 changes from 8 measured to 16 effective bytes per
step and B6 changes from 28 to 64. B4 remains 28. Prediction errors do not
change. The result is explicit and reproducible, but it remains a counterfactual
expected-byte scenario without headers, airtime, latency, loss, energy, or
context-staleness semantics.

## When to revisit

Revisit after deciding whether repeated seeds or another resource measurement
is the next smallest informative experiment. Do not add adaptive communication
machinery solely because the accounting audit is complete.
