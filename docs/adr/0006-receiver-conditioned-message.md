# ADR 0006: isolate receiver-conditioned message learning before resource-aware gates

## Context

M3 showed that a sender-local fixed bottleneck can improve the held-out
receiver prediction task, but it did not condition the message on what the
receiver already knew. M4 should test that distinction without introducing
packet loss, quantization, send/no-send decisions, or reinforcement learning.

## Decision

Keep B0–B4 unchanged and add:

- **B5 explicit innovation:** send the two-float difference between the
  sender-local causal track and the receiver's last-known target estimate;
- **B6 learned receiver-conditioned message:** feed the frozen sender GRU latent
  and nine-value receiver context into a small projection, send seven floats by
  default, and train the receiver head on next-target prediction.

The default B6 payload is seven `float32` values (28 bytes), exactly matching
M3 B4. Train/validation episode splits and the complementary visibility loss
weight remain unchanged. Zero-message and deterministic shuffled-message
interventions are reported as message-use diagnostics, not additional baselines.

## Alternatives

- Add a send/no-send gate now: deferred until the relevant resource is measured.
- Charge receiver context as a network message: deferred, because M4 first
  isolates whether conditioning changes the representation at all.
- Train the GRU end to end: rejected for this milestone because it would mix
  world-model and communicator learning.
- Use only a projection of the sender latent: retained as B4 so the conditioning
  variable has a direct equal-cost reference.

## Consequences

M4 makes the learned message policy observable: its payload cost, parameter
count, normal prediction, zero-message prediction, and shuffled-message
prediction are all recorded. The default run improved complementary MAE from
0.0269 (B4) to 0.0203 (B6) at 28 bytes, while zeroing and shuffling degraded it
to 0.2725 and 0.5260. This is one seed on a deterministic vector fixture, not a
superiority claim. B5/B6 use simulator-side receiver context as optimistic
zero-cost side information, so the result is not a complete channel accounting.

## When to revisit

Revisit when repeated seeds or a changed task show whether B6's gain is stable,
or before M5 introduces an explicit cost for receiver context, message
frequency, latency, precision, or a send/no-send decision.
