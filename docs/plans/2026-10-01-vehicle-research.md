# Vehicle predictive-communication research implementation

## Scope and acceptance

The user authorizes a technical migration, not just the conceptual UI. Preserve
tracking M0–M5 as historical evidence, and add a reproducible vehicle-oriented
research lane. No novelty, driving-safety, physical-radio, or camera/LiDAR claims.
No browser/emulator verification. Existing MPE2/PyTorch/NumPy infrastructure only.

1. Reuse MPE2 particle integration behind a thin road/neighborhood adapter, with
   two vehicle observers, three tracked pedestrians, real geometric occlusion,
   variable seeded trajectories, and future labels from recorded simulator steps.
2. Train local observation embeddings/independent GRU states and object-specific
   predictive states for multi-horizon global position forecasting. Ground truth
   is training/evaluation supervision only, never sender or receiver input.
3. Freeze local model; train receiver-state fusion and compare B0–B6. B6 selects
   one sender object token based on an explicitly delivered receiver context.
   Fusion updates a learned object predictive state before the common forecast
   head. It is per-tick fusion, not yet a feedback-to-GRU communication rollout.
4. Separate training, validation/checkpoint selection and locked test episodes;
   repeat seeds, report all/receiver-hidden/complementary subsets and scenario
   controls. Evaluate zero/shuffled messages and shuffled sender context. Report
   negative effects rather than arranging a success scene.
5. Serialize packets and context explicitly; report forward and reverse bytes,
   matched-forward and context-charged comparisons, model parameter counts,
   config/seed/data/checkpoint provenance. No simulated latency/loss claims.
6. Export an artifact-backed vehicle inspection route using real learned outputs,
   distinct from the unchanged conceptual story and original recorded replay.
7. Write an English research-paper draft with equations, protocol, preliminary
   measured tables and explicit 'TO BE FILLED' sections. Refresh related-work
   references and render paper/book HTML + PDF with the existing Quarto toolchain.

## Ownership

- Root: world model, communication training/evaluation, serialization/export,
  CLI/config, integration and final checks.
- Neighborhood executor: env adapter, data batch/collector, focused data tests.
- Researcher: primary sources/BibTeX and license findings (no code imports).
- Paper writer: paper/related-work documentation only after implementation
  contract/evidence are available; no invented results.

## Verification / stop

Focused causal/data/wire/state-fusion/split tests, baseline historical tests,
full pytest, Ruff, JavaScript checks, successful bounded repeated-seed run,
replay artifact consistency, and freshly rendered paper/book outputs. Stop with
explicit visual/hardware/external-dataset/robustness gaps. Do not make a positive
research conclusion a completion requirement.


## Completion evidence (2026-10-01)

- Implemented MPE2 neighborhood adapter, causal trajectory labels, learned local
  world model, B0–B6, serialized packets, split isolation and artifact-backed viewer.
- Default 96×24 protocol completed for seeds 0, 1, 2; tracked summary copied from
  the fresh aggregate. Visibility/scenario mask-name collision repaired and
  regression-tested before the final run. Receiver hidden + visible counts now
  partition all object-ticks.
- Source/config hashes and per-artifact SHA-256 recorded; exporter refuses changed
  artifacts. Replay selection is the fixed first eligible test episode/tick, not
  a message-benefit filter.
- Complementary ADE B6 1.391 m vs B4 1.361 m and B5 0.723 m. Selector collapsed
  to a fixed object slot per run; no positive adaptive-selection claim.
- Full pytest: 81 passed (two upstream deprecation warnings); Ruff check/format
  passed; Node story/recording tests and actual artifact validation passed.
- Paper and book HTML/PDF rendered with existing Quarto/tectonic. No browser or
  emulator verification. Visual acceptance, external datasets, real sensors,
  driving control, persistent recurrent fusion, calibrated uncertainty and
  channel impairments remain explicit gaps, not hidden completed features.
