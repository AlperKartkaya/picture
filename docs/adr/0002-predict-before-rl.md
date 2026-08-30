# ADR 0002: learn prediction before reinforcement learning

## Context

The research question concerns predictive state and useful inter-agent
communication. Adding a learned policy or a reinforcement-learning algorithm
would introduce another source of behavior before the observation/action/data
contract is understood. The first task also has simple scripted behavior that
can generate trajectories deterministically.

## Decision

M1 trains a small shared-parameter GRU world model with supervised
next-observation prediction from scripted trajectories. It uses teacher-forced
MSE for optimization and an autoregressive rollout for inspection. No RL
algorithm, learned controller, communication module, or message cost is part
of M1.

## Alternatives

- Train PPO or another MARL policy first: rejected because it would entangle
  control learning with the predictive-communication question.
- Predict hidden simulator state directly: rejected because that would grant
  access to information excluded from each agent's observation.
- Use a large pretrained visual/world model: deferred until a small vector
  baseline reveals a specific need.

## Consequences

- The data path is deterministic, cheap to run on CPU, and easy to inspect.
- The model's hidden state is a concrete predictive-state candidate, not merely
  an unexplained encoder embedding.
- A falling teacher-forced loss does not establish long-horizon accuracy or
  communication value; both remain explicit future measurements.

## When to revisit

Revisit when M2 demonstrates a communication need, or when a specific
experiment requires policy-dependent trajectories, stochastic dynamics, or
planning through imagined rollouts.
