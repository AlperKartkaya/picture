# Guided trace cleanup

## Problem

The workbench is larger and harder to understand than the scientific core it is
supposed to explain. The current default view starts at M4/M5, presents many
cards and controls, and assumes the reader already understands the simulator,
trajectory tensors, prediction target, communication baselines, and cost audit.

The result is reproducible, but not learnable.

## Outcome

Make the default workbench answer one question with one recorded transition:

> What does each agent know, what must the receiver predict, what is sent, and
> how does that change the error?

M3-M5 artifacts remain available as recorded advanced evidence. They stop being
the entry point.

## Behavior to preserve

- `uv run predictive-comm-ui` opens without exceptions.
- Simulator smoke, trajectory generation, M1 training, and documentation build
  remain callable through project-owned services.
- Existing M2-M5 artifacts remain readable and discoverable.
- Errors from actions remain visible at the UI boundary; they are not swallowed.
- CLI scripts and scientific modules remain unchanged unless a trace needs a
  small pure helper.

## Scope

- `src/predictive_comm/ui/app.py`
- `src/predictive_comm/ui/services.py` only for a small, tested trace helper
- `tests/test_ui.py`
- `tests/test_ui_services.py`
- `README.md`
- `DESIGN.md`

## Smells and order

1. **Needless UI surface:** four dashboard-like views, repeated status cards,
   and separate controls for every historical milestone.
2. **Duplication:** metric explanations, artifact paths, caveats, and config
   defaults are repeated across many render functions.
3. **Wrong learning order:** the app begins with M4/M5 instead of observation ->
   prediction -> communication need.
4. **Parameter theatre:** dozens of exposed numeric controls obscure the fixed,
   reproducible teaching path.
5. **Weak traceability:** aggregate metrics are visible, but a reader cannot
   inspect one exact sender-visible/receiver-blind transition end to end.

## Fallback inventory

- Missing artifact checks are **grounded UI boundary behavior**: the workbench
  explicitly says which prerequisite is absent. Preserve them.
- UI `try/except` blocks that display the original exception are **grounded UI
  boundary behavior**: preserve visible error evidence.
- YAML loaders that silently return `{}` on parse/read failure are **masking
  fallback slop**. Remove the UI dependency on these loaders instead of adding
  another fallback.
- `dict.get(..., default)` chains in experiment launch code silently create an
  alternate configuration. Stop duplicating config parsing in the UI; launch
  the canonical scripts/configs instead.

## Passes

1. Add regression tests for the preserved service boundary and the new
   step-by-step trace contract.
2. Add one pure trace builder over an existing trajectory artifact.
3. Replace the dashboard with three small views:
   - **Understand one step** (default)
   - **Run the basics**
   - **Recorded evidence**
4. Keep advanced M2-M5 results read-only and collapsed under recorded evidence.
5. Update README and DESIGN to describe the actual learning path.
6. Run targeted UI/service tests, full tests, Ruff, compile check, and a browser
   smoke inspection.

## Stop condition

- Default UI shows a real recorded sender-visible/receiver-blind transition.
- Every displayed number has a name, shape/unit, source artifact, and role.
- The app explains B0 and B2 before mentioning learned B6.
- App code is substantially smaller than the current 1,568 lines.
- Existing scientific tests still pass.

## Completion evidence

- Default trace selects M2 artifact episode 3, step 0: sender visible, receiver
  blind, B0 MAE `0.5007`, ideal B2 MAE `0.0000`.
- `src/predictive_comm/ui/app.py` reduced from 1,568 to 424 lines.
- `uv run pytest -q`: 42 passed, with two upstream PettingZoo deprecation
  warnings.
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run python -m compileall -q src scripts tests`: passed.
- Quarto produced non-empty canonical HTML and PDF outputs.
- Streamlit served HTTP 200 on the local port and all three views passed
  `streamlit.testing.v1.AppTest` checks. A native browser was unavailable on the
  execution surface, so pixel-level visual inspection was not claimed.
