# M5 receiver-context cost audit

**Status:** Complete
**Date:** 2026-09-01
**Scope:** Account for the receiver context that M4 currently treats as free.

## Question

Does the receiver-conditioned result still look efficient when the information
needed to condition the sender is assigned an explicit, measured byte cost?

## Deliberate boundary

This milestone is an accounting audit, not a new communicator. It will not add
packet loss, latency, quantization, send/no-send gating, reinforcement learning,
or a second training path. It will reuse the checked-in M4 JSON artifact and
recompute only the cost columns.

## Current implementation contract

- B5 needs the receiver's two-value last-known target estimate: 2 `float32`
  values = 8 context bytes per refresh.
- B6 currently receives the full nine-value receiver context
  `[observation(7), last_known_target(2)]`: 9 `float32` values = 36 context bytes
  per refresh.
- The default audit assumes a fresh context exchange on every evaluated step
  (`refresh_frequency=1.0`).
- B0--B4 do not receive sender-conditioning context and keep their measured
  payload costs unchanged.

The adjusted cost is explicitly labelled **effective payload plus context bytes**.
It is a counterfactual accounting scenario, not proof that a real network sends
these exact packets. The source M4 result remains available for comparison.

## Evidence and acceptance criteria

1. `m5_cost_audit.json` records the source M4 metrics path, source git commit,
   context dimensions, float size, refresh frequency, per-step and total adjusted
   costs, and inherited MAE values.
2. The workbench exposes a bounded **Run M5 cost audit** action only after M4
   metrics exist, and **Inspect evidence** shows measured versus adjusted costs.
3. Tests cover B5/B6 context-byte calculations, zero-frequency compatibility,
   invalid frequency rejection, JSON round-trip shape, and UI visibility.
4. The book explains the accounting assumption, distinguishes measured payload
   from counterfactual context cost, and records the next question without
   introducing a gate or quantizer.
5. The canonical HTML/PDF book outputs are freshly rendered and non-empty.

## Stop condition

Stop after the audit is reproducible and documented. Decide whether the next
milestone should test repeated seeds or a different resource; do not add M6
probes or M5 adaptive machinery in this pass.
