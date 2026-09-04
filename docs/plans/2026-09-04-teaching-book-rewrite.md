# Teaching-book rewrite plan

## Goal

Turn the book from a chronological project report into a teaching text for a
programmer with undergraduate mathematics and no prior study of world models,
learned communication, JEPA, or multi-agent reinforcement learning.

## Reader contract

The reader can follow Python, vectors, functions, probability, gradients, and
basic linear algebra. Every project-specific or research-specific term must be
introduced only after a concrete problem makes it necessary.

## Conceptual order

1. A physical tracking scene with one hidden target.
2. Local observations and partial observability.
3. Why a single observation is insufficient; prediction and memory.
4. The minimal meaning of “world model.”
5. Why communication becomes useful.
6. What a message could contain and what it costs.
7. How the scenario maps to tensors and repository code.
8. How to design a fair experiment.
9. How to inspect a learned message without inventing semantics.
10. Why representation-prediction methods such as JEPA become relevant later.
11. Worked repository evidence and its limits.
12. Failures, lessons, and related-work reading practice.

## Reader-facing milestone removal

Remove milestone codes and implementation-chronology language from:

- all Quarto chapters and glossary;
- README;
- developer-workbench guide;
- Streamlit labels and explanations;
- DESIGN.md.

Milestone identifiers may remain in artifact/config filenames, source module
names, lab-notebook entries, and ADRs because those are historical or internal
records rather than conceptual prose.

## Teaching devices

- Begin with an ASCII scene before definitions.
- Use one-step numerical examples with two-dimensional positions and velocity.
- Show tensor shapes beside the values they contain.
- Map concepts to exact functions only after explaining the concept.
- Put taxonomies after examples, not before them.
- State what every experiment cannot establish.

## Verification

- Search reader-facing prose for milestone codes and the word “milestone.”
- Render HTML and PDF.
- Verify both canonical outputs are non-empty.
- Run UI tests, full tests, Ruff, and compile checks.
- Check the first rendered page contains the physical scenario and no assumed
  world-model vocabulary.

## Completion evidence

- Reader-facing milestone search: no matches in the book sources, README,
  DESIGN.md, developer-workbench guide, or Streamlit prose.
- Quarto render: HTML and PDF both completed successfully.
- Canonical HTML: `docs/book/_book/index.html` (32,144 bytes).
- Canonical PDF:
  `docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf`
  (391,351 bytes, 53 pages).
- Visual PDF inspection: title, contents, opening physical scenario, numerical
  example, conceptual reading order, and evidence boundary render legibly
  without clipping.
- Tests: 42 passed; two PettingZoo deprecation warnings remain.
- Ruff formatting: 67 files already formatted.
- Ruff lint: all checks passed.
- Python bytecode compilation: passed.
- Remaining render note: LaTeX reports non-fatal overfull-box warnings for a
  few long inline paths or table entries.
