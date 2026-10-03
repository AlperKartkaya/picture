# Documentation and reproduction

Start with [What we research and what we build](book/01-project-question.qmd)
([rendered HTML](book/_book/01-project-question.html)). It defines the question,
current vehicle result, separate tracking fixture, implementation boundaries,
and ranked **unimplemented** next experiments.

## Read

- Living book: [HTML](book/_book/index.html) · [PDF](book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf)
- Draft paper: [HTML](paper/_output/paper.html) · [PDF](paper/_output/paper.pdf) · [source](paper/paper.qmd)
- Tracked vehicle measurements: [results JSON](../experiments/vehicle_predictive/results.json)
- [Related work](research/related_work.md): focused comparison, not a novelty claim
- [Workbench guide](developer-workbench.md): current controls and missing-artifact behavior
- [Trailer tutorial](recordly-demo-tutorial.md): optional presentation tooling, not research evidence
- [External review brief](research/deep-research-prompt.md): a commissioned-review prompt, not a completed review

## Operate

`uv run predictive-comm-ui` opens the vehicle recorded-output viewer.
`uv run predictive-comm-workbench` opens the tracking workbench with three views:
**Understand one step**, **Run the basics**, **Recorded evidence**. It generates
missing teaching data, runs basic local-model operations and renders the book.
Advanced tracking reruns and the vehicle study are **CLI-only**, not hidden UI
buttons. Both surfaces preserve the same artifact and scientific boundaries.

For a concrete tracking-model tensor trace, run:

```bash
uv run python scripts/inspect_world_model.py
```

### Reproducible study entry points

Run with `uv run python scripts/<script> --config configs/communication/<config>`.

| Study | Script | Config |
|---|---|---|
| Tracking information gap (oracle diagnostic) | `evaluate_communication.py` | `m2_structured.yaml` |
| Tracking causal B0–B4 | `evaluate_communication_baselines.py` | `m3_baselines.yaml` |
| Tracking innovation and conditioned message | `evaluate_learned_communication.py` | `m4_receiver_conditioned.yaml` |
| Tracking expected context-byte audit, requires M4 metrics | `evaluate_m5_cost.py` | `m5_cost_audit.yaml` |
| Tracking five-seed repetition | `evaluate_m5_seed_replication.py` | `m5_seed_replication.yaml` |
| Vehicle B0–B6, train/validation/test | `evaluate_vehicle_communication.py` | `vehicle_predictive.yaml` |

Outputs go under Git-ignored `experiments/artifacts/`. Vehicle runs use its
`vehicle_predictive/` subdirectory; [README](../README.md) includes viewer-export
commands. Missing local artifacts mean missing local evidence, not zero error.
Tracking M5 changes cost accounting, not forecasts; vehicle context packets are
serialized. Neither is measured radio behavior.

## Rebuild after documentation changes

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/book
uvx --from quarto-cli==1.10.18 quarto render docs/paper
```

Book sources live under `book/`; paper sources under `paper/`. The workbench's
**Run the basics** view offers **Render HTML + PDF book** for the book. A change
is incomplete until its nonempty rendered HTML/PDF outputs are freshly built
and inspected at the paths linked above. Rendering alone is not browser, GPU,
physical or scientific acceptance.
