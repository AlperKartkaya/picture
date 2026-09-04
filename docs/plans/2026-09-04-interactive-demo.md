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
