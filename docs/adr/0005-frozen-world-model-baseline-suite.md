# ADR 0005: Compare sender-local messages before adaptive communication

## Context

M2 established a receiver blind spot with an ideal structured message, but the
ideal message read diagnostic ground truth. The next experiment must separate
what the sender can derive locally from how a future policy chooses messages.
It also needs to measure bytes rather than treating vector width as an
automatic communication constraint.

## Decision

M3 keeps the M2 task and episode-level holdout, then evaluates five baselines:

- B0: no message and a causal receiver last-known-position estimate;
- B1: seven raw sender-observation floats (28 bytes by default);
- B2: four sender-local constant-velocity track floats (16 bytes);
- B3: the complete frozen M1 GRU latent (64 floats, 256 bytes);
- B4: a learned seven-float linear projection of that frozen latent (28 bytes).

B1 and B2 use sender observations only. B3 and B4 train receiver fusion heads
after the GRU has been frozen. The target position is an offline supervised
label, never a message input. The default B4 width equals B1's payload so an
equal-cost comparison is explicit.

## Alternatives

- Keep the M2 oracle as the main comparison: rejected because ground truth would
  hide the sender-sensing problem.
- Train the world model and communicator end to end: deferred because it would
  conflate representation quality with communication-head optimization.
- Use dimensionality alone as cost: rejected because payload bytes depend on
  precision and message frequency.
- Add quantization, packet loss, or send/no-send gates now: deferred until the
  baseline suite identifies a measurable need for those mechanisms.

## Consequences

The M3 experiment is still a supervised, fixed-message comparison, not a
receiver-conditioned communication policy. It makes the sender-local boundary,
frozen-world-model boundary, and equal-cost B1/B4 comparison inspectable. B3
may spend more bytes without improving prediction; that outcome is informative
and should not be hidden. The checkpoint stores the frozen GRU and both fusion
heads, while metrics store losses, parameters, split counts, and payload costs.

## When to revisit

Revisit after repeated seeds or a larger task confirm the baseline trade-off, or
if the complementary subset becomes too small. The next architecture change
should answer a specific question about receiver conditioning, event-triggered
sending, innovation coding, or a realistic channel.
