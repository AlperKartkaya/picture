# Read evidence from a partial checkout

The workbench currently gates M4, the M5 cost audit, and repeated seeds behind
the presence of all three JSON files. This conceals available evidence and makes
an incomplete checkout look less useful than it is.

Scope: keep the three views and existing services; change presentation only.

1. Add regression coverage for M4-only, cost-only, seed-only, and empty artifact
   directories, using temporary fixtures rather than altering recorded runs.
2. Render each result and its figure independently. Keep M4/M5 read-only and
   show each missing file's precise existing CLI command and prerequisite.
3. Explain the checked-in replay/book versus generated local evidence in the
   README, workbench guide, and book's artifact walkthrough.
4. Render HTML/PDF first, then run AppTest and appropriate repository checks.
   Inspect the updated UI in the browser and the relevant PDF page.

Stop when a newcomer can inspect any available stage and reproduce a missing
one without being sent to an unrelated action. No new experiments, dependencies,
artifact registry, or frontend architecture.
