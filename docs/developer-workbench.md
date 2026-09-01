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
M4 evaluation boundary, and the latest recorded result. It also identifies the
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
- cost: measured `float32` payload bytes per step;
- training boundary: frozen local GRU for M4, learned message projection and
  receiver head.

It then shows a provenance table containing the config, seed, episode/horizon
counts, sensor range, validation split, focused-step count, and trajectory
source. The artifact manifest gives the exact paths and contents for the M4
`.npz`, `.json`, `.pt`, and `.png` files, plus the rendered book outputs.

The latest M4 table and figure report both focused and all-step values. The
zero-message and shuffled-message rows are labelled as interventions, not
trained baselines. The trajectory viewer uses the exact selected `.npz` path and
states that the plot is a deterministic point-dynamics visualization.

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
API/command. Current M4 evidence is a one-seed result on a small vector fixture,
with simulator-side receiver context treated as zero-cost side information. It
does not establish generalization, a complete network protocol, physical
realism, or superiority over all possible communication designs.

## Automation remains available

CI and reproducibility still use direct commands. The workbench is a thin,
descriptive local layer, not a replacement for `pytest`, configuration files,
or scripted experiments.
