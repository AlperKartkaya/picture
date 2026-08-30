# 2026-08-28 — Repository bootstrap

- **Question:** What is the smallest executable environment that makes partial observability and cooperative tracking concrete?
- **Hypothesis:** A deterministic two-agent vector environment is sufficient to validate interfaces before introducing a learned model.
- **Change:** Added `CooperativeTrackingEnv`, tests, package metadata, documentation skeleton, and CI configuration.
- **Experiment:** Reset twice with seed `7`; run zero-action episodes; run PettingZoo's `parallel_api_test`.
- **Result:** Pending local verification.
- **Interpretation:** This milestone tests software/data contracts, not predictive learning or communication quality.
- **Next question:** Which scripted trajectories create a measurable information gap between agents for M1/M2?
