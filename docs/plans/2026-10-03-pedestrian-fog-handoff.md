# Pedestrian continuity and visible occluder

- Lock the pedestrian's display positions across visibility and ending boundaries
  with regressions before editing. Keep source model outputs unchanged.
- Remove the second humanoid drawn at a future forecast: it looks like the real
  pedestrian teleporting when direct sight resumes. Keep a labeled forecast ring
  as communicated knowledge, separate from the physical pedestrian.
- Let the physical pedestrian emerge through per-fragment fog instead of hiding
  its whole mesh when its center is blocked. Keep hidden labels suppressed.
- Exempt the van's own materials from its occlusion fog, not from sensor range;
  leave shared car/world materials and the region behind the van unchanged.
- Run Node/Python/lint checks and rebuild book HTML/PDF. No browser/emulator,
  new dependencies, experiment changes, retraining or commits.

## Verification

- Regressions failed before the repair and pass afterward: 19 Node tests plus
  the existing story assertions; 82 Python tests; Ruff, syntax and diff checks.
- Independent read-only review confirmed a 1.334 m gap between the old forecast
  humanoid and the physical pedestrian at direct-view emergence. It found no
  remaining blocker in the marker/fragment-mask/van-material repair.
- Source experiment data and motion remain unchanged. Book HTML/PDF rebuilt;
  visual/GPU acceptance remains unverified under the no-browser constraint.
