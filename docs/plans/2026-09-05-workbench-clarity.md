# Workbench clarity pass

## Problem

The three workbench views are the correct boundary, but information inside them
is still visually flat. Actions look like one list, and recorded results do not
consistently keep the prediction target, metric, evaluation subset, config,
seed, input trajectory, and output artifacts together.

## Scope

- `src/predictive_comm/ui/app.py`
- `tests/test_ui.py`

Scientific services, configs, models, artifacts, and the three-view navigation
remain unchanged.

## Changes

1. Preserve the already ordered one-step explanation and its exact provenance.
2. Turn the basic actions into ordered stages that state their input, purpose,
   config, and output path before the button.
3. Add one plain-language evaluation contract to Recorded evidence.
4. Present each recorded stage with its own provenance and limitation instead
   of mixing metrics and file locations across the page.
5. Extend AppTest coverage for the evaluation and provenance copy.

## Stop condition

All three views render without exceptions; the existing actions remain
available; advanced runs remain read-only; and a reader can identify what is
predicted, how error is calculated, which subset is evaluated, and where its
data and evidence files live.
