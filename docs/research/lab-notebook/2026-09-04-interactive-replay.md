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

## Continuation: receiver already sees

### Question

Can the same interface expose a real case where communication is redundant or harmful rather than showing only improvement?

### Experiment

Exported source ticks 12–31 of validation episode 123. Agent A is blind for the complete window; Agent B gains direct target visibility at source tick 16. Compared the receiver-conditioned prediction with the unchanged no-message prediction on all 16 receiver-visible ticks.

### Result

The receiver-conditioned message has higher error on 10 of 16 receiver-visible ticks. Its mean coordinate-MAE change relative to no communication is −0.004645, where a negative change means worse. The demo opens this scenario paused at source tick 16, where the no-message spatial miss is 0.040 and the post-message miss is 0.080.

### Interpretation

The current protocol sends every step and can perturb a receiver that already has fresher local evidence. This is one recorded software fixture, not proof that learned communication is generally harmful. It makes send/no-send value a concrete later question without adding a gate now.

Within the receiver-visible window, post-message MAE falls from 0.056286 at first sight to values below the fixed 0.027500 no-message MAE for six consecutive later ticks, then rises above it at the final tick. Elapsed visible time and post-message error have Pearson correlation −0.836 in this single window. This is a descriptive pattern, not a causal explanation: the replay cannot distinguish adaptation to receiver context, trajectory position, learned-state drift, or another correlated factor.

The timeline now exposes every tick as helped (+), hurt (−), or no clear change (·). The UI threshold is ±0.0005 coordinate MAE, so the ten strictly negative values appear as nine clear regressions plus one visually negligible change.

Across the same 16 receiver-visible ticks, mean coordinate MAE is 0.027500 with no communication, raw observation, structured state, or explicit innovation; 0.014448 with the full predictive state; 0.018784 with the fixed bottleneck; and 0.032145 with the receiver-conditioned message. These are episode-local descriptive values. The replay comparison control now permits any of these implemented methods to occupy the synchronized reference lane, so the learned message can be compared directly with a simpler baseline rather than only with no communication.

### Next question

Before adding another mechanism, what explains the mixed 6-help/10-hurt pattern across the receiver-visible portion of this episode?
