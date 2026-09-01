# Documentation outputs

The editable living-book source is under [`book/`](book/). The repository also
keeps the freshly rendered outputs visible so the author does not need Quarto
installed merely to read the result:

- [HTML book entry point](book/_book/index.html)
- [PDF book](book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)

After changing `.qmd`, `_quarto.yml`, `references.bib`, or another documentation
input, open the workbench's **Read the book** view and select **Freshly render
HTML + PDF**. The equivalent automation command is:

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

A documentation change is incomplete until both canonical output files exist,
are non-empty, and have been inspected. The UI shows both paths and provides
PDF/HTML downloads.

The workbench has four intentionally separate views: **Overview** explains the
current question, **Run pipeline** runs bounded operations, **Inspect evidence**
defines the target/split/metric and shows provenance/artifacts, and **Read the
book** renders and downloads the explanatory documentation. This separation is
part of the product design; a button or plot should not be mistaken for an
evaluation definition.

## M2 comparison

The historical M2 action in **Run pipeline** runs the reproducible comparison
without requiring terminal commands. It collects a narrow-range dataset, evaluates B0 (causal
no communication) and B2 (ideal structured state), and displays visibility
counts, target-position error, payload bytes, and the generated trade-off
figure. The same action is available for automation as:

```bash
uv run python scripts/evaluate_communication.py \
  --config configs/communication/m2_structured.yaml
```

M2 artifacts are disposable files under `experiments/artifacts/`; the checked-in
config, evaluator, tests, and book text are the reproducible record. B2 is
explicitly an oracle upper bound because it reads diagnostic ground truth.

## M3 baseline suite

The historical M3 action also runs without requiring terminal commands. M3
compares B0 no communication, B1 raw observation sharing, B2 a
sender-local structured track, B3 a frozen full GRU representation, and B4 a
fixed learned bottleneck. The default B4 width is seven `float32` values, so it
has the same 28-byte payload as B1. B1/B2 are causal sender-local estimators;
B3/B4 train receiver fusion heads after freezing the local GRU.

The automation path is:

```bash
uv run python scripts/evaluate_communication_baselines.py \
  --config configs/communication/m3_baselines.yaml
```

The service writes `m3_metrics.json`, `m3_baselines.pt`,
`tracking_m3_trajectories.npz`, and `m3_communication_tradeoff.png` under
`experiments/artifacts/`. The JSON includes held-out visibility counts, exact
message dimensions and bytes, all-step and complementary errors, train/validation
losses, parameter counts, and an explicit B1/B4 equal-cost flag. The workbench
shows the same table and figure and preserves the ground-truth-label and frozen
world-model caveats.

## M4 receiver-conditioned communication

The primary M4 action in **Run pipeline** retains B0–B4,
adds B5 (an explicit two-float innovation/residual), and trains B6 (a learned
receiver-conditioned message) while the local GRU is frozen. B6 defaults to
seven `float32` values, so its 28-byte payload matches B4 exactly. The workbench
also displays deterministic zero-message and shuffled-message ablations so a
low error cannot be explained by a receiver head that ignores the message.

The automation path is:

```bash
uv run python scripts/evaluate_learned_communication.py \
  --config configs/communication/m4_receiver_conditioned.yaml
```

M4 writes `m4_metrics.json`, `m4_receiver_conditioned.pt`,
`tracking_m4_trajectories.npz`, and `m4_communication_tradeoff.png` under
`experiments/artifacts/`. B5/B6 use simulator-side receiver last-known context
as optimistic zero-cost side information. That boundary is recorded in the
metrics and is not a complete network or deployment accounting; charging this
context is the next resource hypothesis.
