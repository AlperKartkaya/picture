# Research clarity and bounded cleanup

## Target and boundaries

Make the research question, implemented experiment, recorded outcome and next
falsifiable step obvious. Keep tracking M0–M5, vehicle results, immutable replay
artifacts, simulator/model semantics and the existing workbench controls.
No new dependency, model, dataset download, training sweep or architecture migration.

## Behavior lock and fallback resolution gate

Baseline: 82 Python tests pass (two upstream PettingZoo warnings).
Before implementation changes, add tests for known M4 baseline cost handling and
unknown/misspelled baseline rejection. Confirm both masking-fallback regressions fail on the old code.

- M5 `.get(name, 0)` silently makes unknown baselines free of receiver-context
  cost: **masking fallback slop**. Replace with explicit known-schema lookup;
  all CLI/service/replication callers already share this evaluator.
- Demo occupied-port retry: **grounded fail-safe**, errno-specific, reports the
  actual URL and does not stop other servers. Existing primary/error tests cover
  it; preserve it.
- Missing optional evidence sections/figures: **grounded availability boundary**,
  missing paths remain visible and independent sections remain inspectable.
  Preserve partial-checkout regression coverage.
- M5 missing float-width metadata: **masking fallback slop**. Independent review
  confirmed M4 has always serialized this field; require metadata or an explicit
  override. Test both rejection and an intentional override, not an invented
  historical compatibility boundary.
- Installed Quarto -> pinned uvx: **grounded external-tool availability**,
  preserving command and output/error evidence; test both paths and exit statuses.
- Missing Git commit -> visible `unknown`: **grounded provenance availability**,
  does not claim a verified commit; preserve the sentinel.

## Ordered passes

1. Delete only proven redundant code/content. Remove duplicate command-result
   representation: independent review confirmed `DocumentationBuild` has no
   exports/imports/callers; return existing `CommandResult`, with no alias.
2. Remove duplicated/stale documentation instructions: docs/README points to
   current workbench guide and CLI scripts instead of advertising removed UI
   controls. Keep historical studies and media, not blanket deletion.
3. Fix M5 unknown-name masking at the shared boundary. Clarify README and book
   scope: vehicle ADE/metres and tracking MAE/world units are distinct; forward
   bytes are not matched total information. Expand the existing project-question chapter
   as the canonical implemented/gap/next-study map, linked from README.
   Replace two raw Unicode pi symbols in the existing implementation chapter
   with equivalent math notation to repair missing PDF glyphs.
4. Reinforce cost/compatibility tests. Re-run focused tests after code passes,
   full pytest/Node suites, Ruff/format, lockfile, smoke and diff checks. Render
   book HTML/PDF and inspect the updated existing chapter/PDF. Document researched next steps
   with primary-source links; proposed studies remain unimplemented.

## Review separation and stop

Root writes this plan; an independent code-reviewer reviews before code edits
and checks the final diff. Pre-edit review requested the float-metadata and
chapter-ownership corrections above; both are adopted. Broad advanced CLI/service orchestration duplication
is deferred: deleting supported historical entrypoints requires a separate
contract decision, not a speculative refactor. No architectural consensus run
is needed for the bounded edits; no migration is attempted.

Stop when selected passes are verified, rendered outputs exist, results and
vehicle source hashes are unchanged, and gaps are explicitly ranked with
acceptance/falsification criteria. Leave user-owned untracked files untouched.

## AI SLOP CLEANUP REPORT — execution evidence

- **Scope:** two shared Python boundaries; README/docs navigation; existing book
  question/index/failure chapters; two PDF math glyphs; related-work follow-up.
- **Behavior lock:** baseline 82 tests passed. Unknown-baseline and missing-width
  regressions failed before repair. Known B0–B4 costs, explicit width override,
  installed/pinned renderer paths and captured success/failure output are tested.
- **Fallback gate:** both selected masking fallbacks now raise explicit errors;
  occupied-port retry, optional-evidence visibility and Quarto availability paths
  preserved. No architectural migration attempted.
- **Passes 1–4:** no supported study/history deleted as speculative dead code;
  duplicate `DocumentationBuild` deleted in favor of `CommandResult`; stale UI
  instructions and decorative README badge/trailer stack removed; shared error
  contract repaired; 11 regression cases added. No new dependency or abstraction.
- **UI/design:** content hierarchy simplified, not a CSS/layout redesign.
  Existing accessibility and recorded/concept controls are untouched.
- **Quality gates:** 93 Python tests pass (two upstream deprecation warnings);
  7 recording + 12 view Node tests and story assertions pass; JS syntax, Ruff
  lint/format, uv lock check, simulator smoke, compileall and diff checks pass.
  No configured typechecker or dedicated security scanner: N/A, not a claimed
  type/security certification. Changed subprocess paths do not add shell execution.
- **Documentation:** book HTML/PDF rebuilt using pinned Quarto 1.10.18; updated
  chapter/result pages visually inspected via PDF PNGs; local Markdown links
  resolve; PDF contains the updated contract/results. New path-table overflow
  repaired, missing pi glyphs repaired. Pre-existing TeX box warnings elsewhere
  remain; browser/GPU acceptance and a full-book visual audit are not claimed.
- **Evidence preservation:** tracked vehicle summary and replay match HEAD byte
  for byte; all six study source hashes match the recorded summary. No training
  or new scientific result is claimed by this cleanup.
- **Changed files:** `m5_cost.py` rejects unspecified resource contracts;
  `ui/services.py` reuses the command-result type; their tests lock behavior.
  README/docs README/index/`01-project-question.qmd` establish one research map;
  `AGENTS.md` repairs a contradictory status sentence; failure/implementation
  chapters repair accounting/glyph text; related work records primary-source
  motivation. Canonical rendered book outputs are refreshed, not deleted.
- **Deferred risks:** tested advanced service/CLI orchestration duplication and
  broad Git-error -> `uncommitted` provenance helpers need a separately scoped
  contract review before consolidation. They are not presented as resolved.
  Selector diagnosis, matched conditioning, temporal baselines and context
  freshness remain proposed experiments, with explicit acceptance boundaries.
- **Final independent review:** APPROVE, zero issues across the scoped diff.
  Reviewer independently reran 93 Python tests and the lint/format/lock/smoke/
  Node/diff gates, and inspected updated PDF pages, including signal-angle math.
