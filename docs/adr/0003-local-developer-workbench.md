# ADR 0003: add a local developer workbench

## Context

The repository's scripts are reproducible but require the author to remember
commands and locate generated files manually. The project also needs a clear
way to inspect simulations, metrics, pipeline state, and freshly rendered book
outputs while learning the system.

## Decision

Add a local Streamlit workbench launched by `uv run predictive-comm-ui`.
Streamlit is used only at the application boundary. Reusable actions live in
project-owned services, and the existing CLI/config paths remain available for
CI and reproducibility. The Quarto `_book` output becomes a visible checked-in
deliverable instead of an ignored local directory.

## Alternatives

- Keep a CLI-only workflow: rejected because it makes routine inspection and
  iteration unnecessarily difficult for the author.
- Build a custom React/FastAPI application immediately: deferred because it
  adds two build systems before the interaction requirements are stable.
- Use a hosted experiment platform: rejected for now because the project starts
  local and should not require accounts, credentials, or paid services.

## Consequences

- Common actions and results are available in one browser surface.
- Streamlit adds a runtime dependency and must be documented transparently.
- UI smoke tests are required, but scientific modules stay browser-independent.
- Generated HTML/PDF book files are version-visible and can increase repository
  size modestly.

## When to revisit

Revisit if the workbench needs complex animation, multi-user access, remote job
queues, or frontend interactions that Streamlit cannot express cleanly. Any
migration must preserve the service boundary and reproducible CLI paths.
