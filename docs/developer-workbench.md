# Local developer workbench

The workbench is the default human-facing control surface for the current
research pipeline. Launch it once with:

```bash
uv run predictive-comm-ui
```

The browser interface then provides:

- **Dashboard** — a fixed simulator smoke check, latest train/validation curves,
  parameter count, rollout figure, and artifact status;
- **Simulation** — a selectable collected episode with target and agent paths;
- **Data & model** — bounded controls for trajectory generation and M1 GRU
  training;
- **Pipeline** — a visual boundary between the implemented local predictor and
  unimplemented M2 communication;
- **Docs** — a fresh Quarto HTML/PDF build, captured renderer output, canonical
  paths, downloads, and an HTML preview.

## Ownership boundary

Streamlit owns widget rendering, browser/server transport, reruns, and session
interaction. `src/predictive_comm/ui/app.py` declares the view. Reusable actions
live in `src/predictive_comm/ui/services.py`; they call the same project-owned
data, training, model, and visualization modules used elsewhere.

The UI does not contain a second world-model implementation and does not invent
metrics. Training writes:

```text
experiments/artifacts/tracking_trajectories.npz
experiments/artifacts/gru_world_model.pt
experiments/artifacts/gru_rollout.png
experiments/artifacts/m1_metrics.json
```

These generated experiment artifacts are intentionally ignored by Git. The
configs, code, tests, lab notebook, and rendered documentation remain the
reproducible record.

## Evidence boundary

A green UI status means the underlying local operation completed. It does not
prove physical hardware, HIL, live operation, communication usefulness, or
scientific generalization. Renderer and training errors must be shown rather
than converted into a generic success message.

## Automation remains available

CI and reproducibility still need direct commands. The UI is a thin local layer,
not a replacement for `pytest`, configuration files, or scripted experiments.
Every important action should remain callable without Streamlit.
