# Predictive Communication Between Distributed World Models

> Autonomous agents learn what information to exchange to improve each other's predictions of a partially observed physical world.

This repository is an open-source research/engineering testbed for cooperative tracking and distributed situational awareness. It asks **what information is worth communicating, to whom, and when**, rather than assuming that a smaller latent vector is automatically better.

## Current status

**M3 is complete locally.** The repository contains a
deterministic two-agent contract fixture, a thin adapter for the maintained MPE2
multi-agent simulator, a scripted trajectory collector, a small supervised
recurrent predictor, and a local developer workbench. M2 demonstrated a receiver
blind spot with an ideal structured-state comparison. M3 now compares causal
sender-local raw/structured messages with a frozen full GRU representation and a
fixed learned bottleneck at an equal measured payload cost. Receiver-conditioned
communication and reinforcement learning remain intentionally out of scope.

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
                           │
                 M3 baseline suite (B0–B4)
                           │
            receiver-conditioned communication is M4+
```

The intended experimental curve is receiver prediction quality against **measured communication cost**, with no communication, structured state, full representation, and learned messages compared fairly.

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run predictive-comm-ui
```

The workbench opens a local browser interface for the simulator smoke check,
trajectory generation, training, simulation views, metrics, rollout figures,
pipeline inspection, and fresh documentation builds. Terminal commands remain
available for CI and automation:

```bash
uv run pytest
uv run python scripts/smoke_test.py
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
uv run python scripts/evaluate_communication.py --config configs/communication/m2_structured.yaml
uv run python scripts/evaluate_communication_baselines.py --config configs/communication/m3_baselines.yaml
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

The package also exposes the same smoke run as:

```bash
uv run predictive-comm
```

## Rendered documentation

The compiled book is kept visible in the repository and rebuilt after book
source changes:

- [Open the HTML book](docs/book/_book/index.html)
- [Download the PDF book](docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)

The `.qmd` files under `docs/book/` remain the editable source; the `_book/`
directory is the freshly rendered deliverable.

## Repository map

- `src/predictive_comm/envs/tracking.py` — deterministic contract fixture for exact vector-observation tests (not a physical simulator).
- `src/predictive_comm/envs/mpe2_adapter.py` — thin boundary around MPE2's maintained reference environment.
- `src/predictive_comm/data.py` — fixed-length trajectory tensors and scripted policy.
- `src/predictive_comm/world_models/gru.py` — local, per-agent GRU predictor (M1).
- `src/predictive_comm/training.py` — deterministic teacher-forced training/validation loop.
- `src/predictive_comm/visualization.py` — actual-vs-autoregressive rollout figure.
- `src/predictive_comm/evaluation/communication.py` — causal B0 and ideal structured B2 comparison (M2).
- `src/predictive_comm/evaluation/m3_baselines.py` — sender-local B1/B2 plus frozen-GRU B3/B4 suite (M3).
- `src/predictive_comm/ui/` — Streamlit workbench and project-owned UI services.
- `tests/` — shape, determinism, episode, external-adapter, data, model, and API tests.
- `configs/` — documented environment and world-model parameters.
- `configs/communication/m2_structured.yaml` — narrow-range M2 visibility and cost settings.
- `configs/communication/m3_baselines.yaml` — M3 baseline, model, and training settings.
- `docs/book/` — living textbook source (Quarto; HTML and PDF targets).
- `docs/book/figures/` — small checked-in figures used by the rendered book.
- `docs/book/_book/` — checked-in, freshly rendered HTML/PDF book outputs.
- `docs/research/` — non-exhaustive literature starting list and lab notebook.
- `docs/adr/` — consequential design decisions.
- `docs/third-party.md` — dependency transparency and ownership boundaries.

## Research guardrails

- Prediction quality, calibration, freshness, bytes, frequency, latency, and compute are measured separately where relevant.
- Structured communication is a first-class baseline; learned latent communication must earn its complexity.
- Negative results and broken assumptions are recorded rather than hidden.
- The motivating domains include UAV/UGV sensing, inspection, search, and monitoring; the core code is not weapon-specific.

See [`AGENTS.md`](AGENTS.md) for the project constitution and milestone definitions.

M2's structured baseline is an evidence-producing comparison, not a learned
communication result: B2 reads diagnostic ground truth to provide an ideal upper
bound. M3 removes that oracle from the deployable comparison: B1/B2 derive their
messages from sender observations, while B3/B4 use a frozen M1 GRU and train only
receiver fusion heads. The next question is whether receiver-conditioned sending
can improve the equal-cost trade-off without hiding its communication policy.
