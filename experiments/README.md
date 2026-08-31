# Experiment registry and artifacts

`registry.csv` is the durable index for reproducible runs. Record the git commit,
configuration, environment, seed, model, and notes for each result. Generated
arrays, checkpoints, and figures belong under `experiments/artifacts/` and are
ignored by Git; do not commit large artifacts by accident.

## M1 smoke commands

```bash
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
```

The default run writes `tracking_trajectories.npz`, `gru_world_model.pt`, and
`gru_rollout.png`. These files are disposable outputs; the checked-in scripts,
configs, and lab-notebook entry are the reproducible record.

The local developer workbench writes the same artifacts plus `m1_metrics.json`,
which powers the dashboard's loss chart and run summary. Launch it with
`uv run predictive-comm-ui`; the generated files remain ignored by Git.
