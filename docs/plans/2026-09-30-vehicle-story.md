# Autonomous-vehicle explanatory story

User-authorized direction: introduce autonomous vehicles as the motivating UI use case.

1. Lock existing recorded replay with its current targeted tests before edits.
2. Preserve recorded HTML as `demo/replay.html`, and preserve its JS/CSS/JSON and scientific pipeline.
3. Make `/` a locally vendored Three.js neighborhood story: ordinary traffic, camera A/representation, camera B/representation, B→A selected message, A update, same-world no-message comparison.
4. Use procedural project-owned vehicles/buildings, no external models. Derive illustrative features, occlusion, fixed embeddings and selected message from one deterministic scene state. Never present these as trained model/probe/driving results.
5. Add pure-state regression tests, shell/accessibility checks, JS CI checks; test desktop/mobile WebGL, all chapters, keyboard, pause/scrub/restart/compare, and old replay.
6. Refresh design/UX/research-boundary docs and book HTML/PDF. No ML architecture, simulator, training, hardware or deployment claims change.

Stop: both experiences usable, fresh tests/browser evidence collected, docs rendered or explicit blocking evidence reported.

## 2026-10-01 visual-direction override

User requests a grounded, realistic 3D scene, dark background/theme, ready-made
icons, and usable modern controls rather than the pastel low-poly presentation.

- Reuse current story state, causal timeline, recorded replay and vendored Three.js.
- Replace pastel/blocky visuals with a dusk neighborhood: beveled car silhouettes,
  glass, metallic bodywork, tires/rims, warm windows/street lighting, asphalt and
  muted vegetation. Reuse shared geometry/materials; no model framework or ML changes.
- Restyle only story HTML/CSS as a restrained dark spatial interface; use vendored
  Lucide SVG icons, accessible touch targets, explicit button labels and focus states.
- Keep exact same-world message-off comparison and illustrative embedding labels.
- Verification boundary: Node tests, Python tests, syntax/lint/static checks only.
  Do NOT use browsers, emulators, screenshots, or visual validation. User owns
  visual acceptance. Existing preview screenshot is an earlier revision, not current evidence.

## Implementation evidence (2026-10-01)

- Grounded dark shell, local Lucide sprite, beveled shared vehicle geometry, PBR
  paint/glass, warm windows/lamps and locally generated static reflections implemented.
- SVG-preserving control updates and browser-native fullscreen wired. The two
  representation tours retract to the shared world before the next chapter.
- Node story regression and JavaScript syntax checks pass. Python suite: 58 passed
  (two existing upstream deprecation warnings). Ruff lint/format and diff checks pass.
- Renderer-free Three.js geometry check: shared body geometry, finite vertices,
  PBR material, tires, and car/van dimensional bounds pass. This is not visual acceptance.
- `$find-skills`: official `anthropics/skills/frontend-design` verified against
  skills.sh and upstream GitHub on 2026-10-01 (942K installs; repository 179257 stars).
  Its coherent-aesthetic guidance was consulted; no skill installation or upgrade.
  Reference: https://skills.sh/anthropics/skills/frontend-design
  Optional installation: `npx skills add anthropics/skills@frontend-design`
- No browser, emulator or screenshot validation for this dark revision.
- Book rebuild through `build_documentation` returned 0; canonical HTML/PDF
  exist and updated HTML includes Lucide and PMREM explanation. TeX emitted
  existing layout/temp-path warnings; PDF layout was not visually validated.
- Read-only code review found the test icon-ID regex excluded digits; repaired
  centrally to include `move-3d`, then full suite passed. No remaining required
  code fix or visual-verification action is pending.
