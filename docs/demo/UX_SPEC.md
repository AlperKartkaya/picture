# Interactive experiment replay: UX specification

## Primary user story

A technically curious newcomer opens the demo and watches a recorded world. They see that two agents have different access to the target, watch the receiver maintain an estimate, observe a real message move from sender to receiver, and see the receiver prediction change. With one control they replay the identical world without communication. A second scenario then shows that sending is not automatically useful when the receiver already has the fresher observation.

The interface succeeds when the viewer can answer: what A saw, what B missed, what B believed, what A sent, how B changed, whether it helped, and what would have happened without the message.

## First 20 seconds

1. Load directly into a playing recorded episode; no landing page.
2. The world consumes most of the viewport.
3. Agent A's and Agent B's sensor boundaries are visible and labeled.
4. The target crosses a period where A sees it and B does not.
5. B's no-message prediction and communicated prediction separate.
6. A packet travels A → B.
7. B's updated prediction moves relative to the next ground-truth target.
8. One prompt offers “Compare without communication.”

## Information hierarchy

### Observe

Ground-truth target and path; agent locations and fields of view; visibility state; receiver belief; before/after next-step predictions; message send/receive animation.

### Understand

Selecting an agent, message, or prediction opens one contextual inspector answering only the selected question.

### Inspect

An advanced disclosure exposes raw observation/message vectors, tensor widths, payload bytes, model labels, seed, source artifacts, and evidence caveats. No latent dimension receives a semantic label.

The disclosure immediately above the world explains the next-position target,
simulator units, Euclidean spatial miss versus coordinate MAE, selected episode
and source ticks, and incomplete payload accounting. These definitions are
available without selecting a particular object. Panel titles and legends occupy
separate rows. The inspector stacks its title, facts, and raw-data disclosure.

## Interaction model

- Play/pause, exact one-tick step, restart, and synchronized timeline scrub.
- A clickable effect strip directly under the scrubber marks each recorded tick as helped (+), hurt (−), or no clear change (·) for the selected method.
- Communication method: no communication, raw observation, structured state, full predictive state, fixed learned bottleneck, explicit innovation, or receiver-conditioned learned message.
- Scenario: switch between a useful-information case and an honest redundant-message failure case without leaving the world view.
- Compare: same world and tick, any implemented reference method versus the selected method. The default remains no communication; structured state versus learned communication requires only one selector change.
- Select: click A, B, target, either prediction, or message.
- Guide: seven anchored highlights over the live interface.
- Keyboard: Space plays/pauses; Left/Right steps; Home restarts; C toggles compare; Escape closes guide/inspector.

## Visual semantics

| Meaning | Rendering |
|---|---|
| Ground truth | solid dark target and continuous history trail |
| Agent A / sender | blue triangle plus label |
| Agent B / receiver | orange diamond plus label |
| Field of view | labeled translucent circle with distinct dash pattern |
| Agent belief | hollow target marker |
| No-message prediction | amber dotted path and cross marker |
| Updated prediction | blue solid path and ring marker |
| Future ground truth | dark bullseye marker |
| Message | directional moving packet with method/payload label |
| Error | spatial line from prediction to future ground truth |

Ground truth, observation, belief, and prediction are never merged. Labels and line styles duplicate color meaning.

## Concrete wireframe

```text
┌ Hidden motion ─ Receiver-conditioned message ─ [Compare] ─ [Guide] ┐
│                                                                    │
│                         RECORDED WORLD                             │
│                                                                    │
│    . . . A sensor . . .                - - B sensor - -            │
│   .       △ A          .              -       ◇ B      -           │
│   .         ╲           .            -         ◌ belief -          │
│   .          ● target ──◎ future     -          ···× before        │
│   .           ══ 28 B ═══════════════════════════► ○ after         │
│                                                                    │
│  A sees target       B target hidden       message changed B       │
├ live trace: see ● → remember ● → predict ● → send ● → update ● ──┤
│  |◀  ◀  ▶  ▶|  t=1.8 s    ├────────●──────────────┤               │
└──────────────── selected: MESSAGE A→B ─────────────────────────────┘
   Learned vector, 7 floats / 28 bytes
   Before error: spatial line 0.31       After error: spatial line 0.02
   [Advanced: raw values and artifact provenance]
```

This passes the no-paragraph test: visibility, predictions, message direction, payload, and spatial error are visible in the world.

## Scenario system

### Implemented: Hidden motion

Select a real validation episode containing sender-visible/receiver-blind transitions. The target uses constant-velocity dynamics. The scenario must not claim acceleration, packet delay, uncertainty, or autonomy beyond the scripted controller.

### Implemented: Receiver already sees

Replay source ticks 12–31 from validation episode 123. Agent A remains blind; Agent B gains direct target visibility at source tick 16. The receiver-conditioned method is worse than no communication on 10 of the 16 receiver-visible ticks, so the UI opens this scenario at the first measured regression. The case demonstrates that the current every-step protocol can transmit redundant or harmful information; it does not prove a general failure of learned communication.

### Deferred

- Limited communication: payload sizes may be compared, but there is no learned budget response.
- Different receiver knowledge: requires a third receiver and trained evidence.
- Communication unavailable: requires an explicit channel or schedule.

## Artifact schema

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

Coordinates and predictions come from existing artifacts or deterministic project functions. Animation phase within a tick is explanatory, not measured radio latency.

## Comparison behavior

Both lanes reference the same frame and world coordinates. No communication is the default reference, but any implemented method can become the left-hand reference. Methods change only message/prediction overlays, not world motion or visibility. The status states which method has the lower spatial miss at the selected tick. Aggregate MAE remains advanced evidence.

## Agent inspector

Sender selection shows sensor status, observed target when visible, local belief, and learned-state width. Receiver selection shows sensor status, last-known target, no-message prediction, and updated prediction. Raw vectors are advanced-only.

## Message inspector

Show sender, receiver, method, tick, payload, before/after spatial error, and recorded values. Learned channels remain unnamed. Receiver-conditioned messages disclose the optimistic receiver-context assumption.

## Timeline

One scrubber owns world, comparison, trace, message, and inspector state. A compact, keyboard-accessible effect strip uses the replay's per-frame error change to jump directly among helpful and harmful moments; symbols duplicate color. Changes within ±0.0005 coordinate MAE are shown as “no clear change.” Send/receive/update phases explain causality but are not measured network latency.

## Guided mode

Seven anchored steps adapt to the selected evidence. Hidden motion shows B losing sight and benefiting from fresher sender information. Receiver already sees pauses on a measured regression, shows that A is blind while B has direct sight, and explains that the current protocol still sends every step. It is not a tutorial modal.

## Intentionally omitted

Training controls; long prose; milestone IDs; paper navigation; semantic latent bars without probes; uncertainty without a probabilistic model; acceleration; packet loss; latency; gating; variable-rate allocation; multi-recipient behavior; human meanings for arbitrary learned dimensions.

## Implementation sequence

1. Export one real versioned replay window.
2. Validate schema, synchronized methods, provenance, and errors.
3. Render world/FOV/entities/predictions in accessible SVG.
4. Add playback, stepping, scrubber, and method selection.
5. Add synchronized counterfactual comparison.
6. Add live causal trace, contextual inspector, and guide.
7. Add responsive, reduced-motion, and keyboard behavior.
8. Run unit, lint, static-server, browser, accessibility, and visual checks.
