# Design

## Source of truth

**Status:** Active

**Date:** 2026-10-01

**Product surfaces:** Three.js autonomous-vehicle story, preserved recorded
experiment replay, and separate local developer workbench.

**Evidence reviewed:** `AGENTS.md`, `docs/plans/2026-09-30-vehicle-story.md`,
the tracking pipeline and replay artifacts, the Streamlit workbench, and the
living book.

The vehicle route defaults to artifact-backed learned outputs from the held-out
synthetic study (`demo/data/vehicle-evidence.json`). A mode button retains the
illustrative fixed-projection story. Learned-mode state and message values must
come from the recording; the ground-truth scene is not an input to either model.
The detailed interaction contract is `docs/demo/UX_SPEC.md`.

## Brand

**Personality:** Cinematic but restrained, spatial, direct, technically honest.

**Trust signals:** Same-world counterfactuals, visible occlusion, labeled local
and received information, explicit conceptual-versus-recorded boundaries,
artifact provenance in the recorded replay, and failure cases.

**Avoid:** Admin dashboards, card grids, decorative neon, paper-like pages,
milestone vocabulary, unexplained neural-network boxes, fake learned semantics,
and autonomous-driving claims.

## Product goals

- Make the motivating chain visible: neighborhood → partial local views → local
  representations → selected B → A message → receiver fusion → wider prediction.
- Let a newcomer understand predictive communication in two to five minutes.
- Keep Vehicle A as receiver and Vehicle B as sender throughout the story.
- Make the no-message counterfactual available without changing the world.
- Preserve the cooperative-tracking replay and distinguish recorded learned
  vehicle evidence from concept mode; neither establishes trained driving.

**Non-goals:** Browser-side training, driving control, collision avoidance,
vehicle dynamics, radio simulation, semantic probes, experiment management, or
broad scenario coverage.

**Success signal:** After one run, a viewer can explain what A could not see,
what B observed, why B selected the pedestrian information, how A's prediction
changed, and which parts were illustrative rather than learned.

## Personas and jobs

The primary viewer can program and knows undergraduate mathematics but has not
studied world models or learned communication. They want to see the idea before
reading the implementation.

An advanced viewer wants the scientific boundary: concept mode uses fixed
deterministic browser rules; recorded-model mode uses learned vehicle artifacts, while `demo/replay.html` exposes exported tracking
artifacts, model labels, payloads, seed, and provenance.

## Information architecture

The default route, `demo/index.html`, is one continuous cinematic scene:

1. The Three.js neighborhood occupies the viewport.
2. A compact title and boundary label identify recorded-model or illustrative concept mode.
3. Playback, chapter navigation, timeline scrubbing, restart, and no-message
   comparison stay available without covering the world.
4. Six chapters progressively reveal ordinary traffic, A's representation, B's
   complementary view, the predicted need, the selected B → A message, and A's
   fused wider prediction.
5. Short annotations explain the current transformation; they do not become a
   dashboard or data inspector.

The recorded route, `demo/replay.html`, retains the prior artifact-backed SVG
experience: method and scenario selection, synchronized comparison, causal
trace, effect timeline, contextual inspector, guide, and advanced provenance.

The Streamlit developer workbench remains a separate engineering surface with
its task-based views. It is not embedded in either public explanation.

## Design principles

1. The world is the interface.
2. Show ordinary motion before exposing representation mechanics.
3. Preserve one scene state across with-message and no-message views.
4. Animate causal transformations, not decoration.
5. Label deterministic explanatory values as illustrative.
6. Keep recorded evidence separate and discoverable.
7. Provide one obvious next interaction and a global pause.

## Visual language

Use a grounded dusk neighborhood on a deep charcoal background, not a pastel
toy-town treatment. Opaque dark control surfaces, restrained teal/orange agent
accents, beveled automotive silhouettes, and physically based paint/glass
materials establish the scene. A fixed studio `RoomEnvironment` is filtered once
through PMREM for material reflections; it is not a live reflection, perception,
or environment-sensing feature. Grounded shadows and warm practical lights
replace decorative gradients or neon.

Use the locally vendored Lucide subset for line icons rather than Unicode or
emoji controls. Preserve its full ISC/Feather license text. Maintain readable
contrast and 44 px primary touch targets. The scene, not a dashboard, remains
primary. Browser/emulator visual validation is explicitly user-owned for this
pass; agent verification remains code, static, unit, and document rendering only.

- A grounded neighborhood contains roads, markings, traffic lights, villas,
  trees, pedestrians, and moving vehicles.
- Vehicles use original procedural geometry; no external vehicle asset is
  needed.
- Vehicle A and Vehicle B remain distinguishable by color, label, and role.
- Local visibility uses geometric boundaries and occlusion, never an implied
  probabilistic sensor model.
- Representation components appear as compact labeled features around the
  selected vehicle; projected embedding values remain unnamed.
- The B → A message has a clear direction and contains only pedestrian position
  and velocity; the future-intersection rule explains why the track is selected.
- Fusion visibly expands or updates A's predicted world; the no-message view
  preserves the same scene and omits that information.
- Motion is smooth but optional; reduced motion presents the same chapters
  without essential animated-only meaning.

## Components

- `NeighborhoodScene`: Three.js world, procedural environment, entities, and
  deterministic motion.
- `StoryState`: pure timeline-to-chapter state in `demo/story-state.mjs`.
- `CinematicCamera`: chapter framing for traffic, A, B, transfer, and fusion.
- `RepresentationOverlay`: local features and fixed projected embedding.
- `MessageTransfer`: selected B → A pedestrian information.
- `StoryControls`: play/pause, scrubber, chapter buttons, restart, and
  no-message comparison, plus native fullscreen when the browser supports it.
- `EvidenceLink`: direct route to the preserved recorded replay.

The recorded replay keeps its existing `WorldReplay`, causal trace, method
comparison, contextual inspector, and guided walkthrough behavior. Its replay
schema remains the owner of scientific values.

## Accessibility

- All controls and chapters are keyboard operable with visible focus.
- The native fullscreen control exposes entered/exited state through its label
  and `aria-pressed`, and remains absent when the Fullscreen API is unavailable.
- Every color distinction also uses text, shape, line style, or position.
- The current chapter and explanation are exposed as text.
- Animation can be paused and respects `prefers-reduced-motion`.
- Canvas meaning has a concise accessible description; essential state is not
  available only through WebGL pixels.
- No interaction depends only on hover.

## Responsive behavior

- ≥1100 px: full cinematic composition with controls over safe screen edges.
- 720–1099 px: preserve the world; compact the chapter controls and annotations.
- <720 px: stack text controls below the canvas and keep touch targets usable.
- The recorded replay retains its existing side-by-side-to-stacked comparison
  behavior at the same breakpoints.

## Interaction states

- **Ordinary traffic:** establish the neighborhood before teaching mechanism.
- **A local representation:** focus A and reveal only its geometrically visible
  features and fixed projection.
- **B complementary view:** show the pedestrian information available to B.
- **Predict a need:** project pedestrian motion into A's route and select the
  missing track.
- **Selected message:** send the rule-selected pedestrian state from B to A.
- **A updates:** fuse the received track and show the wider
  future-intersection prediction together.
- **No-message comparison:** preserve time and world state; omit transfer and
  fusion so the causal difference stays legible.
- **Paused/scrubbed:** preserve the exact chapter time and derived state.
- **Fullscreen:** use the browser's native Fullscreen API without creating a
  second scene or playback state.
- **WebGL unavailable:** show the explanatory text and recorded replay link;
  never substitute fabricated evidence.

The recorded replay retains loading, playing, paused, selected, no-benefit,
unavailable-evidence, and artifact/schema error states. It never substitutes
demo data for a failed recording.

## Content voice

Use short present-tense observations: “A cannot see the pedestrian,” “B predicts
A will need this,” and “A adds the message to its local representation.” Call
the browser values “illustrative features” and “fixed projection,” not learned
embeddings or probes.

The recorded replay may use prediction-error and payload terms because its
values come from exported artifacts. It must continue to name the target, units,
sample scope, seed, and source.

## Implementation constraints

- `demo/index.html` is the default conceptual Three.js story.
- Three.js 0.186.1 is vendored locally under `demo/vendor/three/` with its MIT license;
  the demo has no CDN or runtime network dependency.
- `RoomEnvironment.js` and PMREM supply one fixed studio reflection environment
  for PBR materials; they do not render a live reflection or measured scene.
- The locally vendored Lucide SVG subset keeps its complete ISC/Feather license
  at `demo/vendor/lucide/LICENSE`.
- Scene models are original procedural geometry.
- `demo/story-state.mjs` owns deterministic chapter and explanatory state;
  `demo/story.js` renders it; `demo/story.css` presents it.
- Visibility is illustrative deterministic geometry. Embeddings are a fixed
  feature projection, not a trained model or probe. Message selection is the
  explicit future-intersection rule for selecting pedestrian position and
  velocity.
- `demo/replay.html`, `demo/app.js`, `demo/styles.css`, and `demo/data/*.json`
  preserve the existing recorded evidence experience.
- The Python simulator, models, configs, checkpoints, and training pipeline do
  not become a vehicle stack and make no new scientific claim.
- Tests cover pure story state, static semantics, accessibility controls, the
  vendored dependency, and continued availability of the recorded replay.

## Open questions

- [ ] Replace the fixed projection only after a vehicle-specific trained
  artifact and evaluation protocol exist. Owner: research pipeline.
- [ ] Add richer occlusion or driving dynamics only when they answer a measured
  research question. Owner: research design.
- [ ] Add semantic probe overlays only after probe artifacts exist. Owner:
  research pipeline.
- [ ] Decide public hosting after both local routes are accepted. Owner: author.


## October 2 interaction refinement

The story is eighteen seconds, with six unequal beats rather than faster global
playback. Introductory text explains views, a heads-up and an updated forecast;
technical model schemas and costs are retained in expandable details. The
sixteen-value grid is a combined internal summary, not sixteen named features.

Clicking a car or its accessible label enters a paused, lightly zoomed local-view
inspection. Range/van occlusion masks fog unknown regions and suppress hidden
actors/labels. The physical pedestrian is fragment-masked, not center-hidden, so
it emerges progressively from fog on the same continuous path. The van remains
visible within range and only fogs the world behind it. After B→A delivery, A
also shows a mint ring through the occlusion, distinctly labeled as a shared
track or +0.5 s forecast, not a second humanoid at an estimated position.
Unknown surroundings stay fogged; B’s whole view is not copied. A second
click, Escape or Back to story restores the original moment and playback mode.
Path surfaces are depth-separated. Brake materials are per car with rear,
wraparound and high-mounted lamps. Automatic A/B/A close-ups use the same
visibility and shared-estimate rendering as clicks, without pausing playback.
Pullbacks and exploration restore the wider world; explicit inspection overrides
auto selection and retains pause/restore behavior.

Displayed traffic is scripted independently of the original model snapshots.
The van starts farther behind, moves during the intro/final motion beats and
stops with its front before west stop line x=-7. A smoothly decelerates after
11.5 s, stops at center x=-9.3 by 17.2 s, and holds before the line and crosswalk.
The pedestrian finishes on the marked crosswalk at x=-5.3, just ahead of A.
The concept display tour holds A at x=-12.5 so the moving van still masks the
pedestrian before delivery. The existing recorded signal flip stays intact. Frame-specific blocker geometry
feeds vehicle rendering, CPU actor visibility and the fog shader consistently.
Original observations, visibility flags, tensors, forecasts and scores remain
unchanged; displayed poses are not a new learned driving result. The final
15–18 s ending hides learned summaries and explains the illustrative boundary.

Traffic heads now face their approaching lanes: A's lamp normal is −x and B's
is −z, matching the +x/+z vehicle motion. Shared estimates use delivered tracks
or recorded fused forecasts, never hidden simulator coordinates. No-message,
pre-delivery, B-inspection and illustrated-ending views omit this overlay.
