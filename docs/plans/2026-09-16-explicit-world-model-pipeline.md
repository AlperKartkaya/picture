# Explicit world-model pipeline

## Goal

Make the first world-model experiment readable at the level of individual
tensors and learned operations:

```text
observation -> embedding -> action fusion -> GRU state -> prediction
```

## Simplification

- Replace the ambiguous internal term `encoder_dim` with `embedding_dim` in
  active configs, services, evaluators, tests, and model checkpoints.
- Keep the old constructor keyword as a compatibility alias so first-milestone
  checkpoints do not become unusable.
- Remove the unused `trajectory_tensors` helper instead of adding another data
  conversion layer.
- Split the model forward pass into named, testable stages.

## Development

- Expose observation embeddings and GRU inputs in `WorldModelOutput`.
- Add `scripts/inspect_world_model.py` for a two-step, no-training tensor trace.
- Add tests for the exact linear projection + ReLU behavior and intermediate
  shapes.
- Add a book chapter that explains the seven-value observation, embedding
  equation, parameter counts, gradient path, and distinction between embedding,
  predictive latent, and communication message.

## Non-goals

- No visual encoder, JEPA implementation, normalization layer, or new training
  objective is introduced.
- No communication result is changed by this M1 clarity pass.

## Verification

- Unit tests lock shape and embedding behavior.
- The inspection script prints a real fixture trace.
- Existing M2–M5 evaluators continue to use the same model dimensions and
  checkpoint parameter names.
- The book is freshly rendered to HTML and PDF after the source change.
