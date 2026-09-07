# Presentation clarity

Question: Can a reader identify what each result measures and where it comes from?

Change: Expanded the book's experiment and result explanations, grouped workbench
actions, disclosed evaluation and source metadata in the replay, and separated
overlapping panel headings and legends. No scientific mechanism was added.

Finding: M1's displayed position MAE measures agent 0's local x/y fields, whereas
M2–M5 measure target position. The text now distinguishes these targets. The
replay uses Euclidean distance for spatial miss and coordinate MAE for timeline
effects; those definitions are now explicit.

Validation: 48 tests passed with headless Pygame, Ruff passed, and replay browser
inspection identified and corrected a timeline button-width collision on mobile.
HTML and PDF are rebuilt from the same Quarto sources.

Interpretation: Better presentation makes existing evidence auditable; it adds
no evidence for generalization, physical operation, or effective-cost superiority.
The next research question remains bounded by the existing M5 interpretation gate.
