# Predictive Communication Between Distributed World Models

> Autonomous agents learn what information to exchange to improve each other's predictions of a partially observed physical world.

This repository is an open-source research/engineering testbed for cooperative tracking and distributed situational awareness. It asks **what information is worth communicating, to whom, and when**, rather than assuming that a smaller latent vector is automatically better.

## Current status

**M5 cost audit and repeated-seed replication are complete locally.** The repository contains a
deterministic two-agent contract fixture, a thin adapter for the maintained
MPE2 multi-agent simulator, a scripted trajectory collector, a small
supervised recurrent predictor, and a local developer workbench. M2
demonstrated a receiver blind spot with an ideal structured-state comparison.
M3 compares causal sender-local raw and structured messages with a frozen full
GRU representation and a fixed learned bottleneck. M4 adds an explicit
innovation and a learned receiver-conditioned message, with B4 and B6 matched
at an equal measured 28-byte payload cost.

M5 makes the receiver-context assumption explicit without retraining. At the
default refresh frequency of 1.0, B5 is 16 effective bytes per step and B6 is
64 effective bytes per step. The repeated-seed check reruns that unchanged
protocol for seeds 0--4: B6 has lower focused error than B4 on all five seeds,
with a mean paired difference of -0.0084 (B6 minus B4) and sample standard
deviation 0.0044. These are descriptive software results, not a significance
test, generalization claim, complete network protocol, or deployment claim.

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
                 M4 message suite (B0–B6)
                           │
                 measured cost + ablations
```

The intended experimental curve is receiver prediction quality against **measured communication cost**, with no communication, structured state, full representation, and learned messages compared fairly.

The M5 audit deliberately changes only the cost interpretation: it adds the expected receiver-context bytes needed by B5 and B6 and records the inherited prediction errors unchanged.

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run predictive-comm-ui
```

The workbench opens a local browser interface organized into four views:
**Overview** (the question and current milestone), **Run pipeline** (bounded
data/training/evaluation actions), **Inspect evidence** (what was evaluated,
how, provenance, metrics, and artifact paths), and **Read the book** (fresh HTML
and PDF rendering/downloads). Terminal commands remain available for CI and
automation:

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
- `src/predictive_comm/evaluation/m4_learned.py` — explicit B5 innovation and learned receiver-conditioned B6 with zero/shuffle ablations (M4).
- `src/predictive_comm/evaluation/m5_cost.py` — receiver-context cost accounting over recorded M4 metrics (M5).
- `src/predictive_comm/evaluation/m5_replication.py` — repeated-seed summaries and paired B4/B6 variability (M5 continuation).
- `src/predictive_comm/ui/` — Streamlit workbench and project-owned UI services.
- `DESIGN.md` — current information architecture, content voice, and UI scope.
- `docs/plans/` — active corrective plans and acceptance criteria.
- `tests/` — shape, determinism, episode, external-adapter, data, model, and API tests.
- `configs/` — documented environment and world-model parameters.
- `configs/communication/m2_structured.yaml` — narrow-range M2 visibility and cost settings.
- `configs/communication/m3_baselines.yaml` — M3 baseline, model, and training settings.
- `configs/communication/m4_receiver_conditioned.yaml` — M4 message, model, and training settings.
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
communication result: B2 reads diagnostic ground truth to provide an ideal
upper bound. M3 removes that oracle from the deployable comparison. M4 adds
B5's interpretable sender-local innovation and B6's learned receiver-
conditioned message. M5 now audits B5/B6 receiver-context cost without
changing their predictions, then repeats the same protocol across five seeds.
The seed result is a descriptive stability check, not a significance test. A
richer resource model and M6 interpretability remain open; these current
figures are not superiority or deployment claims.
