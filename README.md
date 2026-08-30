# Predictive Communication Between Distributed World Models

> Autonomous agents learn what information to exchange to improve each other's predictions of a partially observed physical world.

This repository is an open-source research/engineering testbed for cooperative tracking and distributed situational awareness. It asks **what information is worth communicating, to whom, and when**, rather than assuming that a smaller latent vector is automatically better.

## Current status

**M1 complete locally.** The repository contains a deterministic two-agent contract fixture, a thin adapter for the maintained MPE2 multi-agent simulator, a scripted trajectory collector, and a small supervised recurrent predictor. Communication and reinforcement learning are intentionally still out of scope.

```text
                         moving target
                              │
                partial local observations
                    ┌─────────┴─────────┐
                    ▼                   ▼
              ┌──────────┐        ┌──────────┐
              │ Agent A  │        │ Agent B  │
              │ local    │        │ local    │
              │ state    │        │ state    │
              └────┬─────┘        └────┬─────┘
                   │                   │
              predictive state z_A   predictive state z_B
                   └───────┬───────────┘
                           ▼
                 future-state prediction
                           ▼
                 (communication is M2+)
```

The intended experimental curve is receiver prediction quality against **measured communication cost**, with no communication, structured state, full representation, and learned messages compared fairly.

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python scripts/smoke_test.py
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

The package also exposes the same smoke run as:

```bash
uv run predictive-comm
```

## Repository map

- `src/predictive_comm/envs/tracking.py` — deterministic contract fixture for exact vector-observation tests (not a physical simulator).
- `src/predictive_comm/envs/mpe2_adapter.py` — thin boundary around MPE2's maintained reference environment.
- `src/predictive_comm/data.py` — fixed-length trajectory tensors and scripted policy.
- `src/predictive_comm/world_models/gru.py` — local, per-agent GRU predictor (M1).
- `src/predictive_comm/training.py` — deterministic teacher-forced training/validation loop.
- `src/predictive_comm/visualization.py` — actual-vs-autoregressive rollout figure.
- `tests/` — shape, determinism, episode, external-adapter, data, model, and API tests.
- `configs/` — documented environment and world-model parameters.
- `docs/book/` — living textbook source (Quarto; HTML and PDF targets).
- `docs/research/` — non-exhaustive literature starting list and lab notebook.
- `docs/adr/` — consequential design decisions.
- `docs/third-party.md` — dependency transparency and ownership boundaries.

## Research guardrails

- Prediction quality, calibration, freshness, bytes, frequency, latency, and compute are measured separately where relevant.
- Structured communication is a first-class baseline; learned latent communication must earn its complexity.
- Negative results and broken assumptions are recorded rather than hidden.
- The motivating domains include UAV/UGV sensing, inspection, search, and monitoring; the core code is not weapon-specific.

See [`AGENTS.md`](AGENTS.md) for the project constitution and milestone definitions.

M1's model is a learning instrument, not evidence that communication is useful yet; that question starts in M2.
