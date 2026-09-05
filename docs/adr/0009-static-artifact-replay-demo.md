# ADR 0009: Separate the explanatory replay from the developer workbench

## Context

The Streamlit workbench exposes commands, tables, and recorded results, but its interaction model does not make partial observability and communication causality spatially understandable. The current experiments already produce deterministic trajectories, checkpoints, and metrics that can power a replay without browser-side training.

## Decision

Use a static HTML/CSS/JavaScript SVG replay as the primary explanatory surface. A Python exporter converts the recorded trajectory, checkpoint, and metrics into the versioned `predictive-comm-replay/v1` contract. `uv run predictive-comm-ui` serves this static experience. The existing Streamlit operations surface remains available as `uv run predictive-comm-workbench`.

The first scenario is “Hidden motion,” not “Hidden acceleration,” because the current target follows constant-velocity dynamics. A second artifact-backed scenario, “Receiver already sees,” deliberately shows a measured regression rather than presenting communication as universally beneficial. The replay exposes only one-step predictions and does not visualize uncertainty, semantic probes, radio delay, gating, or multi-recipient behavior.

## Alternatives

- Extend Streamlit with more native charts and controls: rejected because the world needs a tightly synchronized SVG interaction surface rather than a dashboard layout.
- Add React and a Node production toolchain immediately: deferred because the first vertical slice has limited state and can remain maintainable without another runtime dependency.
- Run PyTorch inference in the browser: rejected because deterministic exported replay is faster, reproducible, and easier to publish.

## Consequences

The explanatory demo is static and shareable, while training stays in Python. A schema boundary now has to be maintained and tested. Any new visual claim requires a corresponding exported artifact field. Scenario-specific guidance must follow recorded visibility and outcomes rather than reuse a fixed success narrative. The developer workbench command changes, but its functionality remains intact under the new alias.

## When to revisit

Adopt a component framework only when richer inspectors or additional scenarios make the project-owned DOM code difficult to maintain. Add semantic or uncertainty layers only after the research pipeline produces evidence for them.
