# 2026-09-04 — World-first interactive replay

## Question

Can the existing recorded experiment explain predictive communication through direct spatial interaction rather than dashboard prose?

## Hypothesis

A synchronized world replay with fields of view, beliefs, before/after predictions, message animation, and an unchanged-world counterfactual will make the causal story understandable without requiring world-model terminology first.

## Change

Added a versioned replay exporter backed by the recorded communication trajectory, checkpoint, and metrics. Added a static SVG application with playback, stepping, scrubbing, method switching, synchronized comparison, contextual inspection, actual learned-channel values, keyboard control, reduced-motion behavior, and a seven-step anchored guide. Kept the developer workbench separate.

## Experiment

Exported episode 102 from `tracking_m4_trajectories.npz`, restored the recorded world model and communication heads from `m4_receiver_conditioned.pt`, and replayed all seven implemented methods. Tested the launcher and static data over HTTP, exercised controls in a browser, and inspected desktop and 680-pixel layouts.

## Result

The exported replay contains 32 synchronized frames and seven methods. Browser inspection shows Agent A's visible sensor region, Agent B's blind region, identical counterfactual worlds, a moving payload, spatial before/after error, a live transformation trace, and selection-driven inspectors. The learned-state inspector explicitly reports that semantic probes are unavailable.

## Interpretation

The current evidence can visually support hidden constant-velocity motion and one-step receiver prediction updates. It cannot support hidden acceleration, uncertainty, learned communication gating, radio timing, or human-readable latent semantics.

## Next question

Can a separately curated recorded run show a genuine redundant-message or failure case without changing the scientific protocol?
