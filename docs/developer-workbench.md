# Local developer workbench

The workbench is the default human-facing control surface for the current
research pipeline. Launch it once with:

```bash
uv run predictive-comm-ui
```

The interface is intentionally organized into four views. Each view answers a
different question; the app does not put every button, plot, and historical
milestone on one screen.

## 1. Overview — what is the project asking?

The overview states the current research question, the active milestone, the
M5 receiver-context cost-audit boundary, and the latest recorded result. It also identifies the
focused subset: held-out steps where the sender sees the target and the receiver
does not. A smoke check is available here as a quick software-health signal.

This page is orientation, not a second experiment. It does not claim that a
green button proves physical, hardware-in-the-loop, live, or scientific
acceptance.

## 2. Run pipeline — what operation should I run?

The pipeline is ordered from left to right in the research sequence:

1. **Generate trajectories** writes a deterministic `.npz` data artifact.
2. **Train M1 GRU** consumes the trajectory artifact and writes the local-model
   checkpoint, metrics, and rollout figure.
3. **Run M4 learned communication** generates its own M4 trajectory artifact,
   trains its frozen local GRU and receiver/message heads, and writes the M4
   checkpoint, metrics, and trade-off figure.
4. **Run M5 receiver-context cost audit** reads the saved M4 metrics and writes
   an expected context-adjusted cost table without retraining.
5. **Run repeated-seed check** reruns the unchanged M4 protocol for a bounded
   seed list, applies the same M5 cost audit to every run, and writes one
   per-seed JSON summary plus a variability figure. It does not tune seeds or
   add a new model/channel mechanism.

The M4 action is self-contained and does not silently reuse an M1 artifact.
This makes the data and training boundary inspectable. Historical M2 and M3
actions remain available in collapsed sections for reproduction, but they are
not presented as the next active milestone.

Every form displays its config path, seed, bounded controls, expected output
paths, and captured stdout/stderr. Failures stay visible in the app.

## 3. Inspect evidence — what was evaluated and where did it come from?

This is the main evidence view. It starts with a protocol table:

- target: next target position `(x, y)`;
- metric: two-coordinate mean absolute error (MAE);
- split: held-out episodes;
- focused subset: sender-visible and receiver-blind steps;
- cost: measured float32 payload bytes per step in M4; M5 also shows
  expected context-adjusted bytes per step
- training boundary: frozen local GRU for M4, learned message projection and
  receiver head.

It then shows a provenance table containing the config, seed, episode/horizon
counts, sensor range, validation split, focused-step count, and trajectory
source. The artifact manifest gives the exact paths and contents for the M4
`.npz`, `.json`, `.pt`, and `.png` files, plus the rendered book outputs.

The latest M4 table and figure report both focused and all-step values.
The zero-message and shuffled-message rows are labelled as interventions,
not trained baselines. The M5 table then adds context dimensions, context
bytes, effective bytes per step, and inherited focused error. It names the
M4 source artifact and warns that the accounting is counterfactual rather
than a captured packet trace. The trajectory viewer uses the exact selected
.npz path and states that the plot is a deterministic point-dynamics
visualization.

The repeated-seed section reports the paired B4/B6 focused-error difference for
each seed, then mean, sample standard deviation, minimum, and maximum for every
baseline. Negative `B6 − B4` values mean B6 had lower focused error on that
seed. The raw values and effective M5 byte costs remain in
`experiments/artifacts/m5_seed_replication.json`; the figure is
`experiments/artifacts/m5_seed_replication.png`.

## M5 cost audit — what resource did we charge?

M4's B5 innovation and B6 learned message use receiver-side context. M5 makes
that previously free assumption visible by charging the expected float32 context
bytes at a selected refresh frequency. The default frequency is 1.0:

- B5: two context floats, 8 additional bytes, 16 effective bytes per step.
- B6: nine context floats, 36 additional bytes, 64 effective bytes per step.
- B0–B4: unchanged because their current composition does not require this
  sender-conditioning context.

The action reads experiments/artifacts/m4_metrics.json and writes
experiments/artifacts/m5_cost_audit.json. It does not retrain, simulate a
wireless link, or establish physical or live-system evidence.

## 4. Read the book — what explains the implementation?

This view renders the Quarto source into both canonical outputs:

```text
docs/book/_book/index.html
docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf
```

The renderer output is captured in the page. The interface exposes the exact
paths, an HTML preview, and a PDF download. A documentation change is incomplete
until both files exist and are non-empty; the same command remains available
for CI and terminal automation:

```bash
uvx --from quarto-cli==1.10.18 quarto render docs/book
```

## Ownership boundary

Streamlit owns widget rendering, browser/server transport, reruns, and session
interaction. `src/predictive_comm/ui/app.py` declares the four views.
Reusable actions live in `src/predictive_comm/ui/services.py`; they call the
same project-owned data, training, evaluation, model, and visualization modules
used by direct commands.

The UI does not contain a second world-model implementation, duplicate metric
formulas, or hidden shell interpolation. The generated experiment artifacts
are intentionally ignored by Git; the configs, code, tests, lab notebook, and
freshly rendered book are the reproducible record.

## Evidence boundary

A successful UI action has exactly the evidence status of the underlying local
API/command. Current M4 prediction evidence is a one-seed result on a small
vector fixture; the repeated-seed check adds descriptive stability evidence
without changing that task. M5's context-adjusted bytes are an expected
accounting scenario, not a packet trace. Neither establishes generalization, a
complete network protocol, physical realism, or superiority over all
communication designs.

## Automation remains available

CI and reproducibility still use direct commands. The workbench is a thin,
descriptive local layer, not a replacement for `pytest`, configuration files,
or scripted experiments.
