# Predictive Communication Between Distributed World Models

> Two partially observing agents test whether a message improves the receiver's
> next-target-position prediction enough to justify its communication cost.

## Start here

```bash
uv sync
uv run predictive-comm-ui
```

The application opens directly into a real recorded world. Play, pause, step,
or scrub while Agent A sees a target that Agent B cannot. Switch message
strategies and compare the same world against no communication. Click an agent,
prediction, or message to inspect the concrete data behind it.
The comparison reference is selectable, so a learned message can also be
replayed directly against structured state or another implemented baseline.

The second scenario is an honest counterexample: Agent B gains direct sight
while Agent A remains blind, yet the current protocol still sends. It opens on
a recorded tick where the learned message makes B's prediction worse.

For trajectory generation, training, and documentation rendering, launch the
separate developer workbench:

```bash
uv run predictive-comm-workbench
```

Start with **Understand one step** in the workbench. If its teaching data is
missing, **Generate the missing teaching example** creates the small M2 fixture.
**Run the basics** separately generates M1 data and trains the local predictor.
The [workbench guide](docs/developer-workbench.md) explains which path to use.

The replay JSON and rendered book are included in Git. Raw trajectories,
checkpoints, and metrics under `experiments/artifacts/` are generated locally
and are Git-ignored. You can explore the recorded replay before training anything;
the workbench reports which local evidence files are present.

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

An exported snapshot of these experiments powers the interactive replay. Local
result files, when present, are inspectable independently in the developer
workbench. A missing M5 file does not hide an available M4 result.
The context audit is expected-byte
accounting, not a packet trace or radio simulation. The five-seed result is
descriptive, not a general superiority or significance claim.

## Reproduce from the terminal

Run these from the repository root. Choose the experiment you need rather than
running the entire list to open the UI. M4 generates its own data and trains its
models; it does not require an earlier M1/M3 output. The M5 cost audit requires
the M4 metrics file. Seed repetition reruns the configured protocol independently
and takes more work than reading an existing result. Commands can replace their
configured local output files; preserve a run separately if you need to keep it.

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
uv run python scripts/export_demo_replay.py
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
- `src/predictive_comm/demo/replay.py` — artifact-to-replay data contract.
- `demo/` — static world-first interactive experiment replay.
- `src/predictive_comm/ui/app.py` — separate Streamlit developer workbench.
- `experiments/artifacts/` — recorded metrics, checkpoints, figures, and
  trajectories.
- `docs/book/` — the living technical book.

## Rendered book

- [HTML](docs/book/_book/index.html)
- [PDF](docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)

This is controlled software evidence. It does not establish physical-vehicle,
hardware-in-the-loop, live-network, deployment, or broad-generalization
acceptance.
