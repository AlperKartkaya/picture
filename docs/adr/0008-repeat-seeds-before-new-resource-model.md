# ADR 0008: repeat seeds before adding another resource model

## Context

M4 compared a fixed learned bottleneck (B4) with a receiver-conditioned learned
message (B6) on one deterministic seed. M5 then charged B5/B6 receiver context
as expected bytes. A richer traffic model could measure headers, airtime, or
staleness, but it would not establish whether the existing prediction difference
is stable.

## Decision

Repeat the unchanged M4/M5 protocol for seeds `0, 1, 2, 3, 4` before adding a
new resource model. Report raw per-seed values plus descriptive mean, sample
standard deviation, minimum, maximum, and the paired B6-minus-B4 focused-error
difference. Keep the study explicitly non-significance-testing.

## Alternatives

- Add packet headers, serialization, latency, or airtime accounting now: richer
  cost semantics, but prediction stability would remain unknown.
- Add M6 probes now: more interpretation before confirming the baseline result.
- Tune the seed list or training separately per method: rejected because it
  would make the comparison less controlled.

## Consequences

The repository now has a small, reproducible stability check and keeps all raw
seed values visible. The default result shows B6 lower focused error on 5/5 seeds,
but B6 still costs more than B4 under M5's context accounting. Five seeds remain
descriptive evidence, not a generalization or significance claim.

## When to revisit

Revisit after inspecting the seed spread and deciding whether another held-out
dynamics/task condition or a concrete resource such as serialization/staleness
would answer the next question better than adaptive communication machinery.
