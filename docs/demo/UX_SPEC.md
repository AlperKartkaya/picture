# Autonomous-vehicle story and recorded replay: UX specification

## Surface contract

The demo has two routes; the vehicle route has two explicitly labeled modes:

| Route | Purpose | Evidence status |
|---|---|---|
| `demo/index.html`, Recorded model (default) | Inspect learned outputs in a cinematic vehicle scene | Held-out synthetic vehicle experiment; not trained driving |
| `demo/index.html`, Concept story | Explain the motivating use case | Fixed projection/rule; illustrative, not learned |
| `demo/replay.html` | Inspect the existing cooperative-tracking experiment | Recorded artifact evidence with synchronized methods and provenance |

Both routes are served by `uv run predictive-comm-ui`. The default route must
link clearly to the recorded replay. Only the artifact-backed mode may carry the recorded-model label. Concept mode
must remain explicitly illustrative.

## Recorded-model contract

`vehicle-recording.mjs` validates the local `vehicle-predictive-replay/v1` artifact,
including tensor shapes, finite values, source paths/hashes and sensor range.
The default mode displays actual observation16, embedding24 and object-state16
values. B6 sends eight learned values with a selected object identifier (39
forward bytes), using a delivered 16-value receiver context (71 reverse bytes).
Its selector collapsed in this study; the scene must not assert adaptive
selection succeeded or attach human semantics to learned dimensions.

The before/after comparison is normal B6 versus the same weights with zeroed
payload and selector, not separately trained B0. Forecast lines use predictions,
not ground truth. Ground truth is available for scoring only. A narrower-error
example does not supersede the negative aggregate result. Fusion changes a
per-tick object state, not the next GRU state. Signals are exogenous and observers
are scripted particles, not controlled cars. Communication animation is not
measured latency. Failed artifact validation falls back to labeled concept mode.

## Primary user story (concept mode)

A technically curious newcomer opens a grounded neighborhood at dusk. Vehicles,
pedestrians, traffic lights, roads, villas, and trees move or sit naturally. The
camera then follows Vehicle A, the receiver, and shows the incomplete local
world representation formed by what A can see. Vehicle B has a complementary
view of a pedestrian hidden from A. B selects only the pedestrian information
that its explicit rule predicts A will need and sends it to A. A fuses the
message and expands its future-intersection prediction. The viewer can pause,
scrub, jump between chapters, and compare the identical scene without the
message.

The interface succeeds when the viewer can answer: what A could see, what B saw
that A could not, what B selected, why the message traveled B → A, how A's
representation changed, and why this scene is explanatory rather than trained
autonomous-driving evidence.

## Eighteen-second story

1. Load directly into ordinary neighborhood traffic; no landing page.
2. Keep the Three.js world as the dominant visual surface.
3. Identify Vehicle A as receiver and Vehicle B as sender without stopping the
   scene.
4. Move the camera to A and reveal A's local visibility and representation.
5. Move to B and reveal its complementary pedestrian view.
6. Show the selected B → A message and A's fused prediction.
7. Keep pause and timeline controls visible throughout.
8. Offer “Compare without message” and “Recorded experiment” as distinct actions.

### Deliberate pacing

| Beat | Story seconds |
|---|---|
| Ordinary world | 0–2 |
| A’s missing view | 2–4.5 |
| B’s complementary view | 4.5–7 |
| What to share | 7–9 |
| Message travels / arrives | 9–11.5 (arrives at 10.8) |
| A’s updated forecast | 11.5–15 |
| Illustrated crossing and stop (same final chapter) | 15–18 |

Chapter holds, camera pullbacks, packet progress and recorded-tick mapping are
retimed together; this is not a playback-speed multiplier. Playback tracks wall
seconds even at low frame rates. The observation is frozen during the two views
and exchange; motion resumes for the final result. B/pedestrian display poses interpolate between recorded ticks. A's stop and the
moving van are scripted presentation motion, while observations, states, forecasts
and scores retain the exact source tick. Direct-sight display visibility follows
the displayed geometry; original visibility flags remain in the source frame. A brief final camera pullback
leaves a readable shared-world end state. Intro/body copy stays short; numerical
schemas, model names and provenance belong in expandable technical details.

### Automatic close-up views

A's first close-up (2–4.1 s), B's close-up (4.5–6.6 s), and the return to A
(11.5–17.2 s) automatically use the same fog/actor/shared-estimate view as a click.
This changes the rendering only: no pause transition, captured return state or
fake click event is triggered. The last .4 s of the first two beats pull back
without fog; the final .8 s gives a wider stopped-world view. Explicit manual
inspection takes precedence and pauses/resumes as before; Explore scene removes
the automatic mask. Camera framing and the panel use the same selected vehicle.

### Inspect a vehicle’s local world

Click a vehicle or its A/B label button to pause at the exact current story time.
The camera gently frames it, and a range/van-occlusion shader leaves its directly
visible world clear while unknown regions are fogged. Hidden labels and other
actors are removed. The pedestrian stays on one continuous physical path;
its fragments emerge from the fog instead of the whole mesh popping into view
when its center clears the van. The van's own surfaces remain visible within
sensor range: it blocks what is behind it, not itself. Display visibility uses the recording's sensor range and the displayed moving
blocker, not the original experiment's parked blocker. This is a geometric visibility explanation, **not an image
decoded from the learned state**; static homes/trees are scene context, not learned
map features. Once B→A delivery completes, A's inspection adds a mint forecast
ring visible through fog and the van. There is no second humanoid at the forecast
position to be mistaken for a teleporting physical pedestrian. This is **shared predictive
knowledge**, not a wider physical sensor field. Recorded mode uses A's first
fused future point (+0.5 s), with the horizon explicitly labeled; concept mode
uses the delivered structured track, advanced from the held observation. Never
place a learned belief overlay using hidden simulator truth. Unknown surrounding
geometry remains fogged. The overlay disappears before delivery, with message
off, in B's inspection, once A has direct sight, and during the unrecorded ending.
It is not B's whole visibility mask or a claim of improved forecast accuracy.

Click the same vehicle/label again, press Escape, or use Back to story to restore
the prior camera, story time, playing/paused and exploration state. Switching to
another car retains the original return state. Keyboard-accessible label buttons
provide the same action. Orbit drags do not count as clicks. Scrubbing/restarting
explicitly leaves inspection and applies the requested playback action.

The summary grid is explained as sixteen values working together. No cell is
assigned an object/class meaning; outlines indicate changed values. Recorded
receipt is described as a forecast update, not guaranteed improvement or proof
that a selected message describes the displayed pedestrian.

### Stable ground surfaces and brake lamps

Villa paths sit above lawns with a physical depth gap; the top faces are no
longer coplanar. Depth testing remains enabled. Each car owns its brake-light
material so one car's deceleration cannot brighten another car's lamps.
Both modes now use a labeled scripted traffic presentation. The van begins
farther behind, moves to the held camera-tour pose, then approaches its stop
before x=-7. A slows after delivery/the 11.5 s motion restart and stops at center
x=-9.3 by 17.2 s; its front stays before the stop-line paint and crosswalk's near
edge x=-6.125. The last .8 s holds the stopped cars; the pedestrian finishes on crosswalk
x=-5.3, about 1.8 scene units beyond A’s front. Concept display A holds at x=-12.5
during the tour so it also remains pedestrian-blind before delivery. Signal states/timing are not
changed: the default source turns A's light red at tick 16 (~13.83 s).

Scripted motion is identical with communication enabled or disabled. The new
moving blocker and stopping poses are not experiment inputs, trained control,
or a new evaluation. Learned tensors/scores retain the original parked-blocker
fixture; the UI badge/details explain this separation. The 15–18 s crossing
ending still hides learned forecasts/summaries. Rear/side-wrap/high-mounted lamps
and local road lighting show braking independently; the van's lamps also respond
to its scripted deceleration. Direct visibility always uses the displayed blocker
for both shader fog and actor masking.

## Six-stage story

### 1. Ordinary traffic

Establish the world before introducing abstractions. Vehicles follow their
deterministic paths; pedestrians move; signals and neighborhood structures make
occlusion and future intersections spatially understandable.

### 2. Vehicle A: local representation

Zoom to Vehicle A. Show the scene features inside its illustrative geometric
visibility region and a compact fixed projection of those features. A cannot
see the selected pedestrian. Do not label projection dimensions with human
semantics.

### 3. Vehicle B: complementary view

Zoom out and then frame Vehicle B. Show that B can see the pedestrian's current
position and motion. Keep A's missing information legible so the complementary
view is causal, not just decorative.

### 4. Predict a need

Project the pedestrian's future motion into A's route. B's explicit rule
identifies the overlap and selects the missing pedestrian track rather than its
entire local representation.

### 5. Selected B → A message

Zoom out enough to show both vehicles. Send current pedestrian position and
velocity toward A. The animation represents information flow, not measured
radio delay, packet behavior, or bandwidth.

### 6. A updates: fusion and wider prediction

Return to A. Add the received pedestrian information to A's local
representation and show the updated future-intersection prediction in the same
view. Distinguish local features from received features by label and shape as
well as color. The no-message comparison holds scene time and geometry fixed
and removes only the message/fusion contribution.

## Interaction model

- Play/pause the cinematic timeline.
- Scrub to an exact story time without changing deterministic world state.
- Jump directly to any of the six chapters.
- Restart from ordinary traffic.
- Toggle the same-world no-message comparison.
- Enter or exit browser-native fullscreen when the Fullscreen API is available;
  fullscreen keeps the same timeline and scene state.
- Follow the recorded-evidence link to `replay.html`.
- Treat the labels over Vehicle A and Vehicle B as passive spatial annotations;
  use the keyboard-reachable chapter buttons to select their story stages.
- Keyboard: Space plays/pauses; Left/Right move along the timeline; Home
  restarts. Chapter controls must be keyboard reachable even if number-key
  shortcuts are also provided.

Scrubbing, chapter jumps, and normal playback all derive from the same pure
story state. The UI does not maintain separate hidden versions of the world.

## Information hierarchy

### Observe

Neighborhood, entity motion, occlusion, local visibility, vehicle roles,
selected message direction, and before/after future-intersection prediction.

### Understand

One short chapter annotation states the causal change at the current moment.
Representation components and selected message fields appear only when the
story needs them.

### Verify the boundary

A persistent concise label states that the scene uses illustrative deterministic
geometry, a fixed feature projection, and an explicit selection rule. A direct
link opens the recorded tracking replay for actual exported experiment values.

## Visual semantics

| Meaning | Rendering requirement |
|---|---|
| Vehicle A | receiver label plus stable color/shape cue |
| Vehicle B | sender label plus a different stable color/shape cue |
| Local visibility | geometric boundary and explicit “local view” label |
| Hidden pedestrian | absent from A's local features; visible in the world where spatially appropriate |
| Fixed projection | compact unlabeled numeric/vector treatment marked “illustrative” |
| Selected information | pedestrian position and velocity, selected by the future-intersection rule |
| Message | directional B → A signal; no fake latency or packet statistics |
| Local feature | one visual treatment and “local” label |
| Received feature | distinct treatment and “from B” label |
| No-message prediction | same scene and time, message path omitted |
| Fused prediction | A's updated future-intersection overlay |
| Vehicle materials | beveled procedural geometry with PBR paint/glass and grounded shadows |
| Reflections | fixed PMREM-filtered studio environment; never labeled live or measured |

Color never carries meaning alone.

## Explanatory state boundary

`demo/story-state.mjs` derives the story from one deterministic clock. Its
visibility test is geometric, its feature projection is fixed, and its message
selection rule chooses the pedestrian state because the pedestrian's projected
motion intersects A's future path while the pedestrian is hidden from A and
visible to B.

These are intentionally inspectable explanatory rules. They are not:

- a learned embedding;
- a semantic probe over a trained representation;
- a trained sender policy;
- an autonomous-driving perception or planning stack;
- a vehicle or radio simulator;
- evidence of safety, physical performance, or generalization.

## Accessibility and responsive behavior

- Playback, scrubber, chapters, comparison, restart, and replay link are
  keyboard operable with visible focus.
- Native fullscreen reports its state in the button label and `aria-pressed`;
  the control is hidden when unsupported.
- Current chapter, vehicle roles, selected message, and comparison state exist
  as DOM text, not only WebGL pixels.
- The canvas has a concise accessible label/description.
- `prefers-reduced-motion` pauses automatic playback or removes nonessential
  interpolation while retaining chapter changes.
- On narrow screens, controls and annotations stack below the canvas; touch
  targets remain usable and no interaction depends on hover.
- If WebGL initialization fails, keep the textual explanation and recorded
  replay link available. Do not substitute invented output.

## Implementation files

| File | Responsibility |
|---|---|
| `demo/index.html` | default story structure, accessible controls, boundary labels |
| `demo/story-state.mjs` | deterministic world/chapter state, visibility, fixed projection, selection rule |
| `demo/story.js` | Three.js scene, camera, animation, overlays, control wiring |
| `demo/story.css` | responsive visual presentation and focus/reduced-motion behavior |
| `demo/vendor/three/three.module.js` and `three.core.js` | local Three.js 0.186.1 runtime |
| `demo/vendor/three/OrbitControls.js` | local camera controls |
| `demo/vendor/three/RoomEnvironment.js` | fixed studio environment used once to generate PMREM reflections |
| `demo/vendor/three/LICENSE` | Three.js MIT license |
| `demo/vendor/lucide/sprite.svg` | locally vendored subset of line icons used by controls |
| `demo/vendor/lucide/LICENSE` | complete Lucide ISC and inherited Feather MIT notices |
| `demo/vendor/README.md` | dependency versions, selected files, licenses, and offline boundary |
| `demo/replay.html` | preserved recorded replay document |
| `demo/app.js`, `demo/styles.css`, `demo/data/*.json` | unchanged recorded replay implementation and artifacts |

All neighborhood and vehicle models are original procedural geometry. The cars
use shared beveled meshes and physically based paint/glass materials. Their
studio reflection is fixed and generated locally, not live. No external model,
texture, environment-map, icon, or other runtime asset download is required.

---

## Preserved recorded experiment replay

The recorded replay remains the evidence surface described below. Its roles are
the original Agent A sender and Agent B receiver; those labels belong to the
tracking experiment and must not be silently rewritten to match the conceptual
vehicle story.

### Recorded primary story

A viewer watches a recorded world, sees that two agents have different target
visibility, observes the receiver prediction change after a real exported
message, and replays the identical world without communication. The
“receiver already sees” scenario preserves the measured case in which the
message can be redundant or harmful.

### Recorded controls

- Play/pause, exact one-tick step, restart, and synchronized timeline scrub.
- Effect strip marking each recorded tick as helped (+), hurt (−), or no clear
  change (·) for the selected method.
- Methods: no communication, raw observation, structured state, full predictive
  state, fixed learned bottleneck, explicit innovation, and receiver-conditioned
  learned message.
- Scenarios: hidden motion and receiver already sees.
- Same-world comparison against any implemented method; default no communication.
- Selection of sender, receiver, target, predictions, or message.
- Seven-step anchored guide and contextual advanced provenance.
- Keyboard: Space play/pause; Left/Right step; Home restart; C comparison;
  Escape guide/inspector.

### Recorded measurement semantics

B predicts the target position one simulation step (0.1 s) ahead. Coordinates
are simulator units. Spatial miss is Euclidean distance to the true next
position. Coordinate MAE is the mean absolute x/y error and drives the per-tick
helped/hurt label; changes within 0.0005 are “no clear change.” Selected moments
do not replace aggregate validation evidence. Payload counts message values and
does not include receiver context, headers, latency, airtime, or energy.

Both comparison lanes reference the same recorded frame and world coordinates.
Methods change message and prediction overlays, not motion or visibility.

### Recorded artifact schema

Canonical schema: `predictive-comm-replay/v1`.

```json
{
  "schema": "predictive-comm-replay/v1",
  "metadata": {"scenario": "Hidden motion", "seed": 0, "dt": 0.1},
  "world": {"limit": 2.0, "sensor_range": 0.6},
  "methods": [{"id": "learned", "label": "Receiver-conditioned message", "payload_bytes": 28}],
  "frames": [{
    "tick": 0,
    "time_s": 0.0,
    "ground_truth": {"target": [0, 0], "target_next": [0, 0]},
    "agents": {"sender": {}, "receiver": {}},
    "methods": {"learned": {
      "message": {"sent": true, "values": [], "payload_bytes": 28},
      "receiver_prediction_before": [0, 0],
      "receiver_prediction_after": [0, 0],
      "error_before": 0.0,
      "error_after": 0.0
    }}
  }]
}
```

Coordinates and predictions come from repository artifacts or deterministic
project functions. Animation phase within a tick is explanatory, not measured
network latency. Artifact/schema failure is shown as an error; the replay never
substitutes conceptual vehicle-story values.

### Recorded intentionally omitted claims

Training controls; semantic latent bars without probes; uncertainty without a
probabilistic model; acceleration; packet loss; latency; gating; variable-rate
allocation; multi-recipient behavior; and human meanings for arbitrary learned
dimensions.

### Traffic-head direction

The bulbs face local +z. Rotate A's head −π/2 so its normal faces −x toward
A's +x approach; rotate B's head π so it faces −z toward B's +z approach.
The signal state still comes from the original observation, not a new controller.
