# Shared knowledge in vehicle inspection

- Preserve geometric direct sight, but add a distinct mint pedestrian silhouette
  to A's inspection after B→A delivery. This represents the fused prediction,
  not a newly unoccluded sensor observation or hidden simulator ground truth.
- Recorded mode uses the first fused forecast (+0.5 s); concept mode uses the
  delivered structured track. Label the source/horizon, render it through local
  fog/occlusion, and remove it before delivery, with message off, when inspecting
  B, when direct sight returns, or in the unrecorded illustrated ending.
- Do not expose B's entire view or unknown surroundings. Reuse the person mesh,
  ring and existing small view module. Retain exact pause/resume behavior.
- Turn each traffic head toward its approaching lane (A travels +x, B +z).
- Write regressions before edits, then Node/Python/lint/static checks and fresh
  book HTML/PDF. No browser, emulator, GPU or visual verification.

## Verification

- New regressions require hidden-pedestrian estimates after delivery, and remove
  them for message-off/pre-delivery/B/direct-sight/illustrated-ending states.
- Recorded overlay uses the first fused forecast, unchanged when hidden scene
  coordinates are replaced. Direct-sight occlusion remains unchanged.
- Signal-normal tests verify both heads oppose their +x/+z approach directions.
- 82 Python tests passed (two upstream deprecation warnings), 16 Node view/recording
  tests plus story assertions passed; syntax, Ruff and diff checks passed.
- No scientific artifacts changed. Visual/GPU acceptance remains unverified;
  no browser or emulator was used. Canonical book HTML/PDF refreshed.
