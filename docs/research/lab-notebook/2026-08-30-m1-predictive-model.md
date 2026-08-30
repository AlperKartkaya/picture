# M1 — deterministic trajectories and a local predictive model

**Date:** 2026-08-30  
**Question:** Can a small local recurrent model learn the next observation from the contract fixture's observation/action history?  
**Hypothesis:** A shared-parameter GRU with independent hidden state per agent should reduce teacher-forced next-observation MSE on the deterministic scripted trajectories.  
**Change:** Added `TrajectoryBatch`, deterministic scripted pursuit collection, `LocalPredictiveGRU`, an episode-level train/validation loop, and an autoregressive rollout plot. Added CPU smoke scripts and shape/behavior tests.  
**Experiment:** 16 episodes × 32 transitions, two agents, default 7-dimensional observations and 2-dimensional actions, 32-dimensional encoder, 64-dimensional GRU latent, Adam at 0.001 for 20 epochs, seed 0. The first 75% of episodes were used for training and the remaining 25% for validation.  
**Result:** Train MSE decreased from `0.268926` to `0.090047`; final validation MSE was `0.088521`. In the held-out visualized rollout (episode 12), agent 0 position MAE was `0.410` at step 1 and `0.191` at step 32, while the plotted path remained visibly biased. The end-to-end data and rollout artifacts were produced on CPU.  
**Interpretation:** The predictor/data path is wired and can fit this simple deterministic fixture, but one rollout is not a generalization claim. The visual gap exposes the difference between teacher-forced and autoregressive behavior. This is not evidence of useful inter-agent communication, realistic dynamics, or robust long-horizon prediction.  
**Next question:** Under a task where agents have complementary partial observations, can any message improve a receiver's future-state prediction over the no-communication baseline at equal measured cost?
