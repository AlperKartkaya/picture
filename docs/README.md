# Documentation outputs

The editable living-book source is under [`book/`](book/). The repository also
keeps the freshly rendered outputs visible so the author does not need Quarto
installed merely to read the result:

- [HTML book entry point](book/_book/index.html)
- [PDF book](book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)
- [Observation → embedding → prediction chapter](book/04-embedding-pipeline.qmd)

After changing `.qmd`, `_quarto.yml`, `references.bib`, or another documentation
input, open the workbench's **Read the book** view and select **Freshly render
HTML + PDF**. The equivalent automation command is:

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

A documentation change is incomplete until both canonical output files exist,
are non-empty, and have been inspected. The UI shows both paths and provides
PDF/HTML downloads.

## Start with one explicit model trace

Before running a communication experiment, inspect the small local predictor:

```bash
uv run python scripts/inspect_world_model.py
```

This command creates a two-step fixture if no artifact is supplied. It prints
the seven-value observation, the linear projection, the post-ReLU embedding,
the action-concatenated GRU input, the recurrent predictive state, the next
observation prediction, and parameter counts. To inspect an existing
trajectory instead, pass `--data path/to/trajectories.npz`.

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
metrics and is not a complete network or deployment accounting. M5 now audits
that context as expected bytes while preserving the original M4 result.

## M5 receiver-context cost audit

M5 is the smallest follow-up to M4: it makes the receiver-context assumption
cost-visible without retraining or adding a channel simulator. The workbench's
**Run pipeline** view enables the audit after M4. Its default refresh frequency
is 1.0, one fresh context exchange per evaluated transition:

- B5 charges 2 float32 context values (8 additional bytes), giving 16 effective
  bytes per step instead of its 8-byte measured message.
- B6 charges 9 float32 context values (36 additional bytes), giving 64 effective
  bytes per step instead of its 28-byte measured message.
- B0–B4 retain their existing measured costs in this audit.

The automation path is:

```bash
uv run python scripts/evaluate_m5_cost.py \
  --config configs/communication/m5_cost_audit.yaml
```

The source is `experiments/artifacts/m4_metrics.json`; the output is
`experiments/artifacts/m5_cost_audit.json`. **Inspect evidence** shows the
source path, context dimensions, measured and effective bytes, and inherited
focused mean absolute error. This is expected-byte accounting, not a packet
trace: headers, serialization, airtime, latency, packet loss, energy, and stale
context remain unmeasured.

## M5 repeated-seed replication

After the cost audit, the next bounded check repeats the unchanged M4/M5
protocol for seeds `0, 1, 2, 3, 4`. This comes before adding another resource
model because the current prediction comparison should first be checked for
ordinary run-to-run variation.

The study reports the raw value for every seed plus descriptive mean, sample
standard deviation, minimum, and maximum. Its paired comparison is:

```text
B6 focused MAE − B4 focused MAE
```

Negative values mean B6 had lower focused error on that seed. The default run
found B6 lower on all five seeds, with mean difference `-0.0084` and sample
standard deviation `0.0044`. This is a stability check, not a significance test
or a generalization claim.

Run it with:

```bash
uv run python scripts/evaluate_m5_seed_replication.py \
  --config configs/communication/m5_seed_replication.yaml
```

The metrics and figure are written to:

```text
experiments/artifacts/m5_seed_replication.json
experiments/artifacts/m5_seed_replication.png
```

The workbench's **Run pipeline** view exposes the same bounded action and seed
controls. **Inspect evidence** shows the paired per-seed table, all-baseline
summary, effective M5 bytes, and the exact source/config paths.


## Vehicle-oriented research paper

The English draft separates implemented methods and measured preliminary
results from explicit **TO BE FILLED** external-data, robustness and calibration
sections. It makes no novelty or driving-safety claim.

- [Editable paper](paper/paper.qmd)
- [Rendered HTML](paper/_output/paper.html)
- [Rendered PDF](paper/_output/paper.pdf)
- [Recorded three-seed metrics](../experiments/vehicle_predictive/results.json)

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/paper
```

The rendering check validates generated HTML/PDF and citations without browser
or emulator verification; visual acceptance remains with the author.

Paper equations use native MathML rather than external math scripts, using
[Quarto's HTML math option](https://quarto.org/docs/output-formats/html-basics#latex-equations).


## Commission a mechanism-level literature review

[Deep-research prompt](research/deep-research-prompt.md) is a self-contained
English brief for an external researcher with no repository context. It includes
the implemented vehicle fixture, preliminary negative results, source-quality
rules, causal method walkthroughs, license checks, and a requested ranked set
of transferable ideas and falsifiable experiments. It commissions research;
it is not itself a completed review.
