# Automatic vehicle views and bounded illustrative traffic

- Reuse manual inspection rendering for automatic A/B/A close-ups, without
  invoking the pause/restore transition. Disable the mask for pullbacks/explore;
  explicit user inspection takes precedence and keeps existing pause/restore.
- Separate displayed traffic from source experiment poses. The van approaches
  from behind, holds with the observation tour, then stops behind west line x=-7.
  A decelerates after delivery and stops with its front bumper behind that line,
  before the west crosswalk's leading edge x=-6.125. Keep recorded signal changes.
- Reuse the existing cubic stopping motion. Pass the displayed blocker through
  mesh, CPU visibility and shader bounds. Never mutate recording inputs, forecasts,
  states, scores, hashes or original visibility flags. Label traffic as scripted.
- Add regressions before implementation for auto view selection/playback invariance,
  moving blocker continuity, bumper bounds, deceleration and source immutability.
- Verify Node/Python/lint and regenerate book HTML/PDF. No browser/emulator/GPU
  validation. No retraining, dependencies, commits or scientific claim changes.

## Verification

- Independent geometry lookup identified the stop line x=-7, crosswalk near edge
  x=-6.125, body front extent ~2.22 and source A→red transition at tick16. The
  source A already passes the line, so a display-only motion boundary is required.
- Independent review caught concept A seeing past the shifted van and an ending
  pedestrian too far ahead of the newly stopped A. Concept display A now holds
  at x=-12.5; the illustrative pedestrian finishes on the marked x=-5.3 crossing.
  Both modes regress first A-blind/B-visible views, post-message shared overlay,
  smooth motion, bumper limits, stop hold and bounded final pedestrian clearance.
- 82 Python tests passed with two upstream warnings; story assertions and 18
  Node view/recording tests passed. Ruff and syntax checks passed. Original source
  serialization, tensor references, metrics and signal state transitions survive.
- Canonical book HTML/PDF regenerated. No browser, emulator or GPU validation;
  visual acceptance and real runtime performance remain unverified.
- Independent re-review reports no remaining blocker: manual/auto/explore
  selection, mesh/CPU/shader blocker consistency, both-mode occlusion and final
  front-bumper clearance verified with fresh Node and targeted Python checks.
