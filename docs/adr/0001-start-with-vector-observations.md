# ADR 0001: Start with vector observations rather than pixels

- **Status:** Accepted for M0–M2
- **Date:** 2026-08-28

## Context

The research question concerns predictive state and inter-agent communication. Pixel perception would introduce a large encoder and a second confound before we know whether communication improves prediction at all.

## Decision

Use two explicit layers. First, keep a small deterministic vector-observation **contract fixture** for fast exact-shape tests. Second, exercise a maintained external simulator through a thin MPE2 adapter. The fixture's observation has seven `float32` values: agent position (2), agent velocity (2), target-relative position (2, zeroed when outside local range), and a visibility flag (1). Its actions are two-dimensional `float32` velocity commands in `[-1, 1]`.

## Alternatives

- Start with RGB observations and a frozen visual encoder.
- Use a heavyweight robotics simulator immediately.
- Build a custom physics engine and rendering stack.

## Consequences

- CPU tests are fast and tensor/data flow is inspectable.
- We can isolate partial observability, prediction, and communication costs.
- The fixture is not evidence about realistic physics; MPE2 supplies the external dynamics smoke path.
- Results do not yet establish performance under realistic visual or physical dynamics.
- A later visual milestone must use the same evaluation/baseline contracts through an adapter.

## When to revisit

Revisit after M2, when no-communication and full-information baselines demonstrate a stable prediction gap and a visual or physical ambiguity is part of the next hypothesis.
