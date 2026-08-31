# ADR 0004: Establish communication need before learning a message

## Context

The central question is not whether another neural network can emit a smaller
vector. Before adding a learned communicator, the task must contain a measurable
information gap and the cost of transmitting information must be explicit.

## Decision

M2 uses the deterministic tracking fixture with `sensor_range=0.6` and compares:

- B0: causal receiver belief with no payload;
- B2: an ideal four-float structured target track, sent every transition.

The evaluator reports one-step target-position error on all transitions and on
the complementary subset where the sender sees the target while the receiver
does not. B2 reads diagnostic ground truth, so it is labelled an oracle upper
bound rather than a realistic sensor or learned communication policy.

## Alternatives

- Start with a learned bottleneck: rejected because it would conflate whether
  communication is useful with how a message is learned.
- Use a wide sensor range: rejected because both agents would often observe the
  target and the information gap would be weak.
- Build a realistic wireless channel first: deferred until the predictive need
  and relevant resource (bytes, frequency, latency, or airtime) are measured.

## Consequences

The M2 result is intentionally simple and interpretable. It establishes a
phenomenon, not learned-communication superiority. The next milestone should
derive structured state from sender observations and preserve B0/B2 as controls.
The narrow-range dataset is kept separate from M1 artifacts.

## When to revisit

Revisit after a sender-side structured baseline and an equal-cost learned
message exist, or if the complementary subset becomes too small under a new
environment/task.
