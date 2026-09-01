# Workbench and book clarity pass

**Status:** Active  
**Date:** 2026-09-01  
**Scope:** Correct M4 presentation before starting M5 research work.

## Problem

The scientific services and artifacts exist, but their presentation asks the
reader to reconstruct too much context. The workbench spreads status, controls,
plots, tables, historical milestones, and documentation across six peer tabs.
Several book chapters are only short placeholders, so terms such as
"sender-only MAE," "receiver context," and "validation split" are easier to
find in implementation details than in a readable explanation.

## Outcome

A developer should be able to answer these questions without reading source
code first:

1. What question is the current experiment testing?
2. What data does it use, where did those data come from, and where are they saved?
3. What is trained, what is frozen, and what information is transmitted?
4. What target and metric are evaluated, on which split and visibility subset?
5. Which files contain the reproducible evidence, and what does each file mean?
6. Which conclusions are supported, and which remain explicitly unsupported?

## Non-goals

- no new communication model, channel simulator, dependency, or hosted service;
- no visual redesign through custom CSS or a component framework;
- no duplication of scientific logic in Streamlit;
- no claim that the one-seed M4 result generalizes;
- no attempt to make every historical control equally prominent.

## Workbench information architecture

Replace six equal-weight tabs with four deliberate views selected from the
sidebar:

1. **Overview** — current research question, milestone status, evidence boundary,
   and a short route through the workbench.
2. **Run pipeline** — three ordered stages: generate trajectories, train the
   local predictor, evaluate communication. M4 is primary; M2/M3 are retained
   under clearly labeled historical controls.
3. **Inspect evidence** — dataset provenance and tensor shapes, evaluation
   protocol, metric definitions, result tables, ablations, plots, trajectory
   view, and an artifact manifest with paths and descriptions.
4. **Read the book** — render status, captured Quarto output, HTML preview, and
   PDF download.

## Book content contract

Every active concept or experiment chapter must provide, in ordinary language:

- the problem and intuition;
- the exact repository objects involved;
- inputs, targets, tensor/data shapes, and data provenance;
- learned versus fixed/frozen components and gradient flow;
- evaluation split, metric definition, and focused subset;
- artifact locations and reproducible command/workbench route;
- supported result, failure modes, and open question.

Planned chapters may describe future work, but they must explain why the topic
exists and the criteria that would justify implementing it. A heading plus one
paragraph is not sufficient.

## Implementation sequence

1. Add UI acceptance tests for the four-view navigation, visible current
   question, evaluation explanation, primary M4 action, artifact descriptions,
   and retained historical actions.
2. Reorganize only `src/predictive_comm/ui/app.py`; keep existing services as
   the single execution path.
3. Expand the short book chapters and clarify the implementation/results
   chapters. Update the glossary and navigation titles.
4. Update `AGENTS.md`, the workbench guide, and README only where they describe
   the presentation contract.
5. Run AppTest, service tests, full tests, Ruff, simulator smoke, M4 CLI smoke,
   and fresh Quarto HTML/PDF rendering.

## Acceptance criteria

- The initial workbench view states the current question and tells the developer
  where to run, inspect, and read.
- The app has four primary views rather than six peer tabs.
- M4 controls show the data source, target, split, metric, learned/frozen
  boundary, payload, seed/config, and output paths before execution.
- Evidence tables use descriptive labels and define both all-step and
  sender-visible/receiver-blind MAE.
- The artifact manifest states what each data, metric, checkpoint, and figure
  file contains.
- Historical M2/M3 controls remain available without dominating the current flow.
- Former placeholder book chapters become descriptive and cross-reference the
  actual code, configs, artifacts, and current evidence.
- Canonical HTML and PDF outputs are freshly rendered and non-empty.
- No new dependency or scientific mechanism is introduced.

