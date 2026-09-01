# M5 repeated-seed replication

**Status:** Active  
**Date:** 2026-09-01  
**Scope:** Repeat the existing M4 prediction experiment and M5 cost audit across
several deterministic seeds before adding another communication mechanism.

## Question

Does the lower focused error observed for B6 relative to B4 persist across
ordinary changes in trajectory generation and model initialization seed?

## Why this option comes first

The current B4/B6 comparison is one controlled run. Measuring another resource
would make the accounting richer, but it would not tell us whether the observed
prediction difference is stable. Repeated seeds therefore provide the more
fundamental next piece of evidence.

## Deliberate boundary

This study reuses the M4 architecture, task, split, losses, and M5 receiver-
context accounting. It will not tune individual seeds, add a significance test,
change the channel, add a send/no-send policy, or save a new family of model
checkpoints. The default protocol uses seeds 0--4 and reports descriptive
statistics only.

## Outputs

- `experiments/artifacts/m5_seed_replication.json` records the exact seeds,
  per-seed focused/all-step errors, visibility counts, effective costs, B6
  ablations, summary statistics, and paired B6-minus-B4 differences.
- `experiments/artifacts/m5_seed_replication.png` shows the paired B4/B6 results
  and mean focused error versus effective bytes.
- The workbench exposes one bounded replication action and a separate evidence
  section that defines every statistic and path.

## Acceptance criteria

1. The same M4 evaluator runs independently for each configured seed.
2. The summary reports mean, sample standard deviation, minimum, and maximum;
   raw per-seed values remain present in the JSON.
3. The B4/B6 comparison is paired by seed and states that negative
   `B6 - B4` error means B6 was lower on that seed.
4. M5 effective byte costs are applied at the configured context-refresh
   frequency without changing predictions.
5. Tests cover seed validation, aggregation, costs, paired differences,
   artifact persistence, and workbench visibility.
6. README, developer documentation, lab notebook, results/protocol chapters,
   and canonical HTML/PDF outputs are freshly updated.

## Stop condition

Stop after the repeated-seed evidence is reproducible, visible, and interpreted.
Do not add a new resource model or M6 interpretability machinery in this pass.
