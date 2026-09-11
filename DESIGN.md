# Design

## Source of truth

**Status:** Active

**Date:** 2026-09-11

**Product surfaces:** Static interactive experiment replay and separate local developer workbench.

**Evidence reviewed:** `AGENTS.md`, existing Streamlit workbench, tracking environment, trajectory artifacts, communication checkpoints, recorded metrics, and the living book.

The detailed interaction contract is `docs/demo/UX_SPEC.md`.

## Brand

**Personality:** Calm scientific instrument, spatial, direct, honest.

**Trust signals:** Synchronized counterfactuals, visible ground truth, explicit observation boundaries, replay provenance, and failure cases.

**Avoid:** Admin dashboards, card grids, decorative gradients, paper-like pages, milestone vocabulary, unexplained neural-network boxes, and fake semantics.

## Product goals

- Make the causal chain visible: world → different observations → different beliefs → message → receiver update → changed prediction.
- Let a newcomer discover partial observability and communication value through direct manipulation in two to five minutes.
- Replay real repository artifacts deterministically rather than fabricate live model behavior.
- Make no-communication counterfactuals first-class.

**Non-goals:** Training controls, experiment management, paper reading, broad scenario coverage, or claims unsupported by the current simulator and probes.

**Success signal:** After one replay, a viewer can explain what A saw, what B missed, what was sent, how B changed, and whether it helped.

## Personas and jobs

The primary viewer can program and knows undergraduate mathematics but has not studied world models, learned communication, JEPA, or multi-agent learning. They want to understand the system without first reading the book.

An advanced viewer may inspect actual vectors, tensor shapes, payload bytes, model labels, seed, and artifact provenance after understanding the spatial story.

## Information architecture

There is one continuous explorable scene, not a set of pages:

1. The world occupies most of the screen.
2. Playback and scenario/method controls sit immediately above it.
3. A synchronized causal trace sits directly below it.
4. Selection reveals one contextual inspector: agent, message, or prediction.
5. Advanced data remains behind an explicit inspector disclosure.

The developer workbench remains a separate engineering surface and is not mixed into the public demonstration.

The workbench has three task-based views: **Understand one step**, **Run the
basics**, and **Recorded evidence**. Each view presents one selected task or
experiment at a time. Introduce the question, data source, prediction target,
and evaluation protocol before the corresponding table. Keep raw tensors,
historical runs, and file manifests in labeled disclosures. The book provides
the connected explanation that these compact interaction surfaces cannot.

## Design principles

1. The simulation is the interface.
2. Show spatial meaning before terminology.
3. Preserve one world state across counterfactual methods.
4. Animate transformations, not decoration.
5. Every encoded meaning must be measured, observed, or clearly labeled as an interface interpretation.
6. Default to one obvious next interaction.
7. Failure and redundancy are legitimate outcomes.

## Visual language

- Warm off-white canvas with dark ink; no glass or neon treatment.
- Ground truth: solid dark target and continuous path.
- Observation: labeled field-of-view boundary plus visible/hidden state.
- Belief: outlined marker.
- Prediction: dashed/fading trajectory ending in a labeled prediction marker.
- Sender and receiver: different shapes as well as different colors.
- Message: moving packet with direction and payload label.
- Before/after: dotted amber versus solid blue, always labeled.
- Typography: readable system sans-serif with a monospace layer only for raw values and provenance.
- Motion: short causal transitions with a global pause and reduced-motion mode.

## Components

- `WorldReplay`: shared coordinate system, entities, FOVs, beliefs, predictions.
- `CausalTrace`: live stages that expose the concrete datum at the current tick.
- `PlaybackControls`: play, pause, step, restart, synchronized scrubber.
- `MethodToggle`: selected method plus an independently selectable synchronized reference method.
- `ContextInspector`: selection-driven agent/message/prediction detail.
- `GuidedWalkthrough`: at most seven highlights anchored to live elements.

The replay schema owns scientific values. Components never invent missing model outputs.

## Accessibility

- Controls and timeline are keyboard operable.
- Every color distinction also uses shape, line style, label, or icon.
- Focus indicators are visible.
- Animation can be paused and respects `prefers-reduced-motion`.
- SVG elements have names and descriptions; current state is available as terse text for assistive technology.
- Desktop is primary; smaller screens stack the inspector below the world.

## Responsive behavior

- ≥1100 px: world plus contextual inspector, with comparison lanes side by side.
- 720–1099 px: world remains full width; inspector moves below.
- <720 px: counterfactual lanes stack but share one timeline; controls wrap.
- No interaction depends only on hover.

## Interaction states

- **Loading:** reserve the world canvas and identify the artifact being loaded.
- **Playing:** advance a deterministic tick and animate message phases.
- **Paused:** preserve the exact state; inspectors remain interactive.
- **Selected:** emphasize one agent/message/prediction without hiding context.
- **No benefit:** explicitly show unchanged or worse error; never celebrate it.
- **Unavailable evidence:** disable unsupported semantics and say what evidence is missing in one sentence.
- **Error:** show artifact/schema failure without substituting demo data.

For workbench evidence, each stage is independently available or missing.
An absent cost audit must not hide an available learned-message result, and an
absent source run must not hide a recorded audit. Missing stages name their
expected file, the existing reproduction command, and any prerequisite. Presence
does not certify that separately recorded stages came from the same run.

## Content voice

Use brief present-tense observations: “B cannot see the target” and “A sends 28 bytes.” Avoid milestone IDs, paper language, acronyms before need, and explanatory paragraphs. Tooltips may use one or two sentences.

This brevity rule applies to the replay scene, not to the book. The book must
teach with connected prose and worked examples. In all surfaces, name the
target, units, sample scope, and origin of a number. The replay identifies its
selected validation episode and explains Euclidean spatial miss separately
from coordinate MAE. Label source paths by their purpose; never show an
unexplained list of filenames as provenance.

## Implementation constraints

- Static HTML/CSS/JavaScript consumes a versioned JSON replay exported by Python.
- Heavy inference and training stay in the research pipeline.
- Both scenarios use the current constant-velocity two-agent fixture; neither is labeled as acceleration.
- “Receiver already sees” opens paused on a measured regression so the failure is inspectable before playback advances.
- The existing Streamlit workbench remains available separately for developer operations.
- No frontend framework or runtime dependency is required for the first vertical slice; the interaction surface is small enough for project-owned SVG and DOM code.
- Tests validate replay schema, artifact provenance, DOM semantics, and launch behavior.

## Open questions

- [ ] Add semantic probe overlays only after probe artifacts exist. Owner: research pipeline. Impact: representation inspector depth.
- [ ] Add receiver-specific multi-recipient comparison only after a third agent and corresponding trained artifact exist. Owner: research pipeline. Impact: receiver-conditioning demonstration.
- [ ] Decide public hosting target after the static vertical slice is accepted. Owner: author. Impact: deployment only, not local functionality.
