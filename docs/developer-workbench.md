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
- **Communication** — M4 B0–B6 controls, equal-cost payload accounting, and
  message ablations, with M3 and M2 retained as historical expanders;
- **Pipeline** — a visual boundary from the local predictor through M2/M3 to
  the implemented M4 learned message and the next M5 resource question;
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

Communication comparisons use separate artifact names so a run never silently
overwrites the local-model evidence:

```text
experiments/artifacts/tracking_m4_trajectories.npz
experiments/artifacts/m4_receiver_conditioned.pt
experiments/artifacts/m4_metrics.json
experiments/artifacts/m4_communication_tradeoff.png
```

The M4 JSON includes all B0–B6 rows, exact bytes and message counts, the
receiver-context side-information caveat, and normal/zero/shuffled B6 message
ablation metrics. The seven-float B6 default is an equal-cost point with M3 B4,
not a claim that either architecture is generally better.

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
