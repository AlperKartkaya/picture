# Interactive demonstration implementation plan

## Goal

Deliver one complete, artifact-backed “Hidden motion” replay that visually teaches the causal role of communication. Do not build a generic dashboard or unsupported scenarios.

## Behavior lock

- Preserve existing scientific evaluation behavior.
- Add exporter tests before binding UI behavior to the replay schema.
- Keep the developer workbench separately launchable.
- Never synthesize semantic probe or uncertainty data.

## Delivery slices

1. UX contract and visual wireframe.
2. Versioned replay model and exporter.
3. Static SVG interaction surface.
4. Playback, counterfactual comparison, inspectors, and guide.
5. Launcher integration and documentation boundary.
6. Test, lint, browser, accessibility, and visual verification.

## Stop condition

A first-time viewer can answer the ten scenario questions in the user brief from the visual replay, and every numeric/model claim can be traced to a recorded repository artifact.

## Completion evidence

- Replay: 32 synchronized frames and all seven implemented communication
  methods, exported from episode 102.
- Scientific sources: recorded trajectory, communication checkpoint, and
  metrics; no browser-side inference or fabricated improvements.
- Interaction: play, pause, restart, step, scrub, method switch, synchronized
  counterfactual, entity/message selection, live pipeline, and seven-step guide.
- Representation boundary: both 64-value learned states and learned messages
  are inspectable; semantic probes are explicitly unavailable.
- Browser QA: launcher HTTP smoke passed; controls exercised; desktop and
  680-pixel layouts inspected visually.
- Automated QA: 47 tests passed, Ruff formatting/lint passed, Python compilation
  passed, JavaScript syntax passed, lockfile check passed.
- Known boundary: the replay shows constant velocity and one-step predictions;
  no uncertainty, learned gating, measured radio latency, or multi-recipient
  communication is implied.

## Continuation: honest failure case

Add one second artifact-backed scenario only after confirming it exists in the
recorded validation split. Episode 123 contains a transition where Agent B gains
direct target visibility while Agent A remains blind. Over B's 16 visible steps,
the receiver-conditioned message is worse than the no-message estimate on 10
steps and has higher mean error overall. Export a bounded window around that
transition as “Receiver already sees,” keep the world synchronized, and adapt
the guide/status language rather than reusing the success narrative.

### Continuation stop condition

- The scenario selector loads a separate checked-in replay, not browser-made data.
- It opens on an actual tick where the message worsens B's prediction.
- Sensor labels, spatial error lines, status text, guide, and synchronized
  no-message comparison all tell the same causal story.
- Tests lock the 20-frame window, visibility transition, and 10/16 regressions.

## Continuation: direct baseline comparison

Keep no communication as the default counterfactual, but allow any implemented
method to occupy the synchronized reference lane. This permits structured state
versus learned-message inspection without changing the recorded world, tick, or
seed. The selected method remains the inspector subject; the status reports
which lane has lower spatial miss at the current tick. Guided mode resets the
reference to no communication so its seven-step causal sequence remains valid.
