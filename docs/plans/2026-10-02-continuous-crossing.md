# Continuous motion and visible crossing finish

1. Lock continuous recorded pose interpolation and unchanged source tensors with
   Node regressions before editing adapters. Keep same-world message comparison.
2. Extend only the ending to 18 seconds. Recorded evidence runs through 15 s;
   15–18 s is a clearly labeled scripted crossing/stop, not recorded driving.
   Concept mode uses the same safe-stop geometry. The pedestrian reaches A's lane.
3. Interpolate display poses only; never interpolate model inputs, forecasts,
   embeddings, visibility flags or scores. Inspection still uses displayed geometry.
4. Make independent rear/side-wrap/high-mounted brake lamps visibly bright and
   tied to actual deceleration or a stopped scripted brake hold, not message receipt.
5. Reuse current helpers and Three.js materials; no dependencies, retraining or
   experiment artifact edits. Verify Node/Python/static checks and render docs;
   no browser/emulator/GPU acceptance claims.

## Verification

- Failing interpolation/ending regressions reproduced the two missing behaviors
  before code edits. Updated adapter passes them with source tensor references
  and serialized source artifact unchanged.
- Actual checked-in recording passes position-continuity checks on both sides of
  tick/ending boundaries, decreasing speed/brake activation in the ending, zero
  final A speed, pedestrian past A's lane, and 0.6-unit front-bumper clearance.
- 82 Python tests passed (two upstream deprecation warnings); Node story assertions
  and 13 recording/view tests passed; Node syntax and Ruff checks passed.
- Canonical book HTML/PDF rebuilt. No browser, emulator or GPU validation; visible
  lamp appearance and runtime frame rate remain human visual acceptance gates.

- Independent read-only review found a no-message/direct-sight copy contradiction
  late in concept mode. Fixed it, added a late-ending assertion, and included
  display visibility in the narrative update key. No motion/brake blocker found.
