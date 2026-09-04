# Predictive Communication Between Distributed World Models

> Two partially observing agents test whether a message improves the receiver's
> next-target-position prediction enough to justify its communication cost.

## Start here

```bash
uv sync
uv run predictive-comm-ui
```

The first page does not start with a learned latent or an aggregate dashboard.
It opens one real recorded transition and shows, in order:

1. the diagnostic world state;
2. each agent's seven-value local observation;
3. the exact two-value prediction target;
4. the no-communication prediction;
5. the four-float ideal structured message;
6. the before/after mean absolute error and the limits of that evidence.

Every number names its source artifact, episode, step, shape, and unit.

## Minimal experiment

```text
moving target
      │
      ├── local observation [7] ──> sender
      │
      └── local observation [7] ──> receiver ──> predict target[t+1] [2]
                                           ▲
                                           │ optional message
```

The first scientific check is deliberately simple:

- **B0 — no communication:** the receiver carries forward its last locally seen
  target position.
- **B2 — ideal structured state:** four `float32` values
  `[target_x, target_y, velocity_x, velocity_y]` provide an oracle upper bound.

B2 reads simulator diagnostic state. It is not a deployable sensor and not a
learned communicator. Its job is only to verify that the fixture contains useful
information which one agent has and the other lacks.

## What exists beyond the teaching trace

The repository also contains recorded experiments for:

- a small GRU that predicts the next local observation;
- no communication versus an ideal structured upper bound;
- raw, structured, full-state, and fixed-projection message comparisons;
- explicit innovation and a learned receiver-conditioned message;
- expected receiver-context byte accounting and a five-seed repetition.

These artifacts remain inspectable in the workbench's **Recorded evidence**
view, but they are not the entry point. The context audit is expected-byte
accounting, not a packet trace or radio simulation. The five-seed result is
descriptive, not a general superiority or significance claim.

## Reproduce from the terminal

```bash
uv run pytest
uv run python scripts/smoke_test.py
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
uv run python scripts/evaluate_communication.py --config configs/communication/m2_structured.yaml
uv run python scripts/evaluate_communication_baselines.py --config configs/communication/m3_baselines.yaml
uv run python scripts/evaluate_learned_communication.py --config configs/communication/m4_receiver_conditioned.yaml
uv run python scripts/evaluate_m5_cost.py --config configs/communication/m5_cost_audit.yaml
uv run python scripts/evaluate_m5_seed_replication.py --config configs/communication/m5_seed_replication.yaml
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

## Code map

- `src/predictive_comm/envs/tracking.py` — deterministic two-agent fixture and
  seven-value observation contract.
- `src/predictive_comm/data.py` — trajectory tensors collected with a scripted,
  non-learning policy.
- `src/predictive_comm/world_models/gru.py` — the encoder, GRU, and prediction
  head.
- `src/predictive_comm/evaluation/communication.py` — transparent B0/B2 check.
- `src/predictive_comm/evaluation/m3_baselines.py` — causal message comparisons.
- `src/predictive_comm/evaluation/m4_learned.py` — learned-message experiment.
- `src/predictive_comm/evaluation/m5_cost.py` — receiver-context accounting.
- `src/predictive_comm/ui/app.py` — guided Streamlit explanation and basic actions.
- `experiments/artifacts/` — recorded metrics, checkpoints, figures, and
  trajectories.
- `docs/book/` — the living technical book.

## Rendered book

- [HTML](docs/book/_book/index.html)
- [PDF](docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)

This is controlled software evidence. It does not establish physical-vehicle,
hardware-in-the-loop, live-network, deployment, or broad-generalization
acceptance.
