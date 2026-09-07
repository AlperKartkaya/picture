# Book clarity pass

## Goal

Make the current book readable as a repository-specific textbook and make every
reported number traceable to its data, split, evaluation subset, metric unit,
configuration, seed, and artifact.

## Bounded changes

1. Correct the opening scene so it describes the implemented distance-based
   visibility fixture and does not imply buildings, cameras, or occlusion.
2. Add a compact evidence-reading guide that distinguishes trajectory, config,
   checkpoint, metrics, and figure files.
3. Expand the experimental-design chapter with the exact M1 and M2--M5 split
   rules, sample counts, target definitions, and metric units.
4. Rewrite the results chapter so each result states what was evaluated, where
   its data came from, how many transitions were scored, what the artifact
   contains, and what the result cannot establish.
5. Correct the M1 result description: its rollout MAE measures agent 0's local
   x/y coordinates, whereas M2--M5 evaluate next target x/y position.

## Scope guard

- Edit book source only; do not change models, experiments, configs, or claims.
- Reuse recorded artifact values without rerunning or extending research.
- Add no dependency or new documentation system.
- Leave rendering and generated-output refresh to the integrating agent.

## Verification

- Check every reported value against the checked-in JSON artifacts and configs.
- Search the book for unsupported building/camera/occlusion language.
- Run a Quarto source parse/render check only if requested by the integrating
  agent; generated output ownership remains outside this slice.
- Review the diff for cryptic milestone-only labels and missing units.
# Final layout and consistency pass

Continue on 2026-09-06: locate remaining TeX overflow warnings in their source,
repair long path presentation and narrow tables without changing the renderer,
check prose against actual message fields, then freshly render HTML/PDF and
inspect affected PDF pages. Preserve all earlier edits and research boundaries.
