# Design

## Source of truth

**Status:** Active

**Date:** 2026-09-04

**Product surfaces:** Local Streamlit teaching workbench and rendered book.

## Product decision

The workbench teaches one transition before it exposes aggregate results. The
scientific core is smaller than the previous dashboard, so the interface must
not make the project look more complicated than it is.

## Primary user question

> What does each agent know, what must the receiver predict, what is sent, and
> how does the message change the error?

## Information architecture

1. **Understand one step** — one real sender-visible/receiver-blind transition,
   with named values, shapes, source artifact, predictions, payload, error, and
   evidence boundary.
2. **Run the basics** — simulator smoke, teaching-trajectory generation, GRU
   training, and book rendering using canonical configs.
3. **Recorded evidence** — read-only artifact summary, transparent information-gap
   comparison, receiver-context caveats, figures, and book download.

Advanced receiver-conditioned results are recorded evidence. They are not the
prerequisite for understanding the environment, observation tensor, prediction
target, or the need for communication.

## Principles

1. Concrete transition before aggregate metric.
2. Observation and target before model name.
3. B0/B2 before learned B6.
4. Fixed canonical config before parameter controls.
5. Exact artifact and code path beside each claim.
6. Visible failures; no silent configuration fallback.
7. Software evidence stays separate from physical, HIL, live-network, and
   scientific acceptance.

## Visual language

Use centered native Streamlit layout, semantic headings, sentence case, small
tables, and restrained Material icons. Do not use custom CSS, decorative KPI
grids, generic badges, or control walls.

## Interaction states

- **Missing input:** name the missing file and the action that creates it.
- **Running:** run the fixed local service synchronously.
- **Success:** show the exact written artifact path.
- **Failure:** show the original exception or command output.
- **Recorded:** never regenerate an artifact merely because it is being viewed.

## Implementation boundary

- `src/predictive_comm/ui/app.py` owns presentation only.
- `src/predictive_comm/ui/services.py` owns local actions and the pure teaching
  trace builder.
- Scientific behavior remains in `data.py`, `world_models/`, and `evaluation/`.
- CLI scripts remain the full reproducibility surface for communication studies.
- No new dependency or component framework is justified by this workbench.

## Accessibility

Use native labels, headings, tables, buttons, and callouts. Every chart must have
adjacent text or tabular values. Meaning must not depend on color.
