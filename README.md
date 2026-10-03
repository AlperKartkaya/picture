# Predictive communication between distributed world models

**What should one agent send to improve another agent's prediction—and is it
worth the communication cost?**

We build a reproducible testbed for agents that observe different parts of a
shared world. Each agent maintains a local predictive state. We compare causal
structured messages and learned messages by future-position error, complete
application-message cost, and zero/shuffle interventions.

```text
local observation → predictive state → message → receiver state → future positions
```

## What we research

Does a receiver-specific message improve prediction compared with raw
observations, structured tracks, a full predictive state or a fixed learned
bottleneck? Lower vector dimension is not automatically lower cost, and learned
communication is not assumed to beat a simple estimator.

**Current result: the tested learned selector does not win.** In the three-seed
vehicle-oriented synthetic study, sender-visible/receiver-blind forecast ADE is
**1.391 m for B6 receiver-conditioned messages**, **1.361 m for B4 fixed learned
bottlenecks**, and **0.723 m for B5 causal innovation**. B6 selects one fixed
object slot per run. B4/B6 match forward packets (39 bytes), but B6 additionally
requires 71 context bytes per tick; they are not equal-total-cost methods.
[Recorded results](experiments/vehicle_predictive/results.json) are preliminary,
in-distribution evidence, not a significance or generalization claim.

The next milestone is **explaining this negative result**, not adding another
model: diagnose selection, isolate conditioning with matched controls, compare
simple temporal predictors, then test context freshness.
[Research contract and ranked gaps](docs/book/01-project-question.qmd)
([rendered chapter](docs/book/_book/01-project-question.html)) distinguish
implemented behavior from proposed experiments and explain the evidence.

## What we develop

- **Current vehicle study:** scripted MPE2 particles, two observers and three
  identity-known pedestrians; local GRU states and trained receiver fusion predict
  positions at 0.5, 1 and 2 seconds. Fusion is per tick, not recurrent feedback.
- **Teaching/historical tracking study:** a separate one-target vector fixture
  with reproducible M0–M5 baselines and receiver-context accounting. Its metric
  is next-position coordinate MAE in world units, not vehicle ADE in metres.
- **Inspection tools:** a Three.js recorded-output viewer, tracking workbench,
  and rendered technical book/paper. Concept mode and presentation traffic are
  explicitly illustrative; neither is a learned driving policy.

No cameras, LiDAR, real radio, physical vehicles, driving safety or broad
external-data generalization have been evaluated. This is not JEPA or RL.

## Run and inspect

```bash
uv sync --locked
uv run predictive-comm-ui         # vehicle recorded-output viewer; concept toggle
uv run predictive-comm-workbench  # tracking teaching example, basics and evidence
```

The viewer loads `demo/data/vehicle-evidence.json`. Click a vehicle to pause and
inspect its local view; click again or press Escape to resume. Scrubbing and a
same-world zero-message intervention remain available. That intervention uses
the same B6 weights; it is not the separately trained no-communication B0.

Reproduce the current vehicle study and export its held-out outputs:

```bash
uv run python scripts/evaluate_vehicle_communication.py \
  --config configs/communication/vehicle_predictive.yaml
uv run python scripts/export_vehicle_replay.py \
  --run-dir experiments/artifacts/vehicle_predictive \
  --output demo/data/vehicle-evidence.json
```

Training writes Git-ignored artifacts; it does not automatically replace the
tracked summary in `experiments/vehicle_predictive/results.json`. Preserve the
source/config/artifact hashes when publishing a new record.

## Read the evidence

- [Book HTML](docs/book/_book/index.html) · [PDF](docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)
- [Draft paper HTML](docs/paper/_output/paper.html) · [PDF](docs/paper/_output/paper.pdf)
- [Documentation and reproduction guide](docs/README.md) · [Workbench guide](docs/developer-workbench.md)
- [Prior-art comparison](docs/research/related_work.md) · [Architecture decisions](docs/adr/)
- [Historical tracking replay](demo/replay.html)
