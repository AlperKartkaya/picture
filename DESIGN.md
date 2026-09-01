# Design

## Source of truth

**Status:** Active  
**Date:** 2026-09-01  
**Product surfaces:** Local Streamlit workbench and the rendered technical book.  
**Evidence reviewed:** `AGENTS.md`, `README.md`, current Streamlit app and tests,
`docs/developer-workbench.md`, book sources, M1--M5 configs, metrics, and figures,
including the repeated-seed study.

## Brand

The project should feel careful, technical, calm, and inspectable. Trust comes
from explicit data provenance, measured quantities, reproducible paths, and
honest limitations. Avoid AI-marketing language, dense control walls, unexplained
abbreviations, decorative dashboards, and visual polish that hides uncertainty.

## Product goals

- Make the current research question and evidence understandable before exposing
  controls.
- Let the author run the project without memorizing commands while preserving the
  same service/config/artifact contracts used by automation.
- Make every displayed number traceable to a dataset, split, metric, and file.

**Non-goals:** hosted experiment management, a general-purpose workflow builder,
custom component systems, or a second scientific implementation in the UI.

**Success signals:** a new reader can locate the current question, run M5 after M4, explain the evaluation, and find its JSON/checkpoint/figure/audit files without opening source code.

## Personas and jobs

The primary persona is the repository author learning and developing the system
locally. The main jobs are: understand the active experiment, run a bounded
configuration, inspect evidence and failures, locate artifacts, and read or
rebuild the book.

## Information architecture

- **Overview:** question, progress, boundaries, next route.
- **Run pipeline:** data generation, local prediction, communication evaluation.
- **Inspect evidence:** provenance, protocol, metrics, seed variability, results,
  trajectories, artifact manifest.
- **Read the book:** render, preview, download, build diagnostics.

M4 remains the current prediction experiment and M5 is its accounting audit. M2 and M3 are historical controls and remain subordinate to the active flow.

## Design principles

1. Explain before offering a control.
2. Show one primary path and keep historical detail optional.
3. Pair every metric with its target, subset, units, and provenance.
4. Pair every artifact path with a plain-language description.
5. Prefer deletion and grouping over adding navigation or components.
6. Distinguish software evidence from scientific, physical, HIL, or live claims.

## Visual language

Use native Streamlit layout and theme. Use sentence case, restrained Material
icons, bordered containers for conceptual groups, no custom CSS, and no more than
four metrics in a row. Typography, spacing, color, elevation, and responsive
behavior remain owned by Streamlit's accessible defaults.

## Components

- Sidebar navigation: four views and brief project metadata.
- Explanation card: question, data, method, evaluation, or evidence boundary.
- Ordered stage card: one pipeline stage with its inputs, action, and outputs.
- Metric definition table: human-readable label, meaning, unit, and subset.
- Artifact manifest: status, path, producer, and contents.
- Historical-control expander: retained M2/M3 actions and evidence.

These are composition patterns in `src/predictive_comm/ui/app.py`, not a new
component library or token layer.

## Accessibility

Use semantic Streamlit headings and labels, visible widget labels, keyboard-
accessible native controls, text in addition to color, and explicit empty/error/
success messages. Preserve readable line lengths and avoid relying on charts
without adjacent tabular values and explanations. Target WCAG 2.1 AA through
native Streamlit behavior and clear content.

## Responsive behavior

Use a wide page for evidence tables and figures, responsive horizontal metric
containers, and at most two fixed columns for comparison. Primary navigation
stays in the sidebar; content must remain understandable when containers stack.

## Interaction states

- **Empty:** explain which action creates the missing artifact.
- **Running:** name the exact stage being executed.
- **Success:** show the output paths created.
- **Error:** show the captured project/service error rather than a generic spinner.
- **Historical:** label older controls and results so they are not mistaken for
  the active experiment.

## Content voice

Use precise, descriptive English. Expand an abbreviation on first use. Prefer
"mean absolute error on sender-visible/receiver-blind validation steps" over
"complementary MAE" until the term has been defined. State assumptions and
unsupported conclusions next to the corresponding result.

## Implementation constraints

Streamlit remains a thin boundary over `predictive_comm.ui.services`. Keep one
app file while it remains manageable; do not add a multipage framework or new
dependency for this correction. Use forms for expensive actions, project-owned
paths/configs, AppTest for initial render and navigation, and the existing CLI
for reproducible automation.

## Open questions

- [x] M5 charges receiver-context delivery as an explicit expected-byte audit.
- [x] The repeated-seed check reports B4/B6 paired variability before another resource model is added.
- [ ] Does the author need a compact comparison export beyond JSON/PNG/PDF?
  Owner: project author. Impact: later workbench convenience only.
