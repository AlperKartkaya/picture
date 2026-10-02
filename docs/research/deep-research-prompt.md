# Deep research prompt: predictive communication between distributed world models

Copy the text below into a deep-research agent. It is self-contained: repository
access is optional. The supplied project snapshot is dated **2026-10-01**;
research coverage should extend through the date the research is actually run.
This file is a research brief, **not a completed literature review**.

---

## Your role and assignment

Act as a research engineer and technical literature analyst with expertise in
multi-agent prediction, cooperative perception, distributed estimation, learned
communication, and world models. Investigate the existing research before
recommending changes to the project described below.

Your assignment is not to produce a list of papers or justify our current design.
Explain **what the strongest relevant methods actually do, how they are trained,
what information they require, what their experiments establish, and what we can
usefully learn or reuse**. Challenge our framing if a simpler established method
answers the question better. Negative findings and evidence against learned
communication are valuable outcomes.

Work independently using public primary sources. Do not ask for repository access
before starting; everything essential is supplied here. Do not implement code,
launch experiments, purchase services, or download large datasets/models. If you
cannot inspect a source or repository, state that limitation rather than filling
the gap from memory. Deliver the report in **English Markdown**.

## 1. Project context: assume no prior knowledge

### Question and motivation

The project is called **Predictive Communication Between Distributed World
Models**. Its central question is:

> Given agents with partial observations and local predictive states, what should
> one agent communicate to improve another agent's future-state prediction, when
> should it communicate, and when is the improvement worth the resources used?

A motivating example is two vehicles in a neighborhood. Vehicle A cannot see a
pedestrian behind an occluder; Vehicle B has a complementary view. B should share
information relevant to A's future prediction, rather than blindly sharing
everything. This is a research motivation, not a claim of autonomous-driving
capability. The same abstraction could apply to cooperative tracking, inspection,
mapping, or distributed sensing.

Use the following operational distinctions:

- **Local world model:** a learned or model-based predictive state updated from
  local observation/action history. A recurrent predictor or a state estimator
  with a transition model can qualify; a static encoder alone does not.
- **Internal representation:** what the agent uses locally to predict.
- **Communication representation:** what another agent needs; it need not be a
  compressed copy of the sender's internal representation.
- **Receiver conditioning:** using an explicit estimate or delivered description
  of what the receiver knows or needs. This information is not free.
- **Predictive utility:** improved future-state prediction, not merely smaller
  vectors, prettier latent plots, better reconstruction, or detection accuracy.

An abstract information flow is:

```text
local history -> predictive state z_i
sender state + available receiver/task/channel context -> message m_i_to_j
receiver state + delivered message -> updated predictive state
updated state -> future-state forecast
```

The author is a senior undergraduate in Computer Engineering with programming,
probability, linear algebra, and simulation background, but not research-level
expertise in world models, information theory, robotics, or learned communication.
Teach the mechanisms without replacing technical detail with analogies. We want
understanding and a reusable open-source experiment, not novelty theater.

### What is actually implemented

The current vehicle-oriented experiment is a **small structured-vector fixture**:

- MPE2 particle integration; two scripted vehicle-like observer particles and
  three persistent, known-identity pedestrian slots.
- Seeded piecewise pedestrian motion, geometric occlusion and range-limited
  visibility. Exact visible positions and a common coordinate frame are assumed.
- No vehicle steering/controller, camera/LiDAR input, identity association,
  physical radio, realistic driving dynamics, or collision-avoidance evaluation.
- Each observer receives 16 values: ego position/velocity (4), signal (1), heading
  (2), and three relative-position/visibility blocks (3 each). Hidden positions
  are zeroed; true pedestrian velocities are not observation inputs.
- Learned observation encoder `16 -> 24`, independently updated local GRU state
  `48`, then three object-specific predictive states of `16` values each.
  Agents share parameters, **not observation histories**.
- A shared head forecasts each object's global 2-D position at 0.5, 1, and 2 s.
  Labels come from actual recorded future simulator states, not analytic
  constant-velocity extrapolation. Coordinates are normalized by 20 m.
- Local models train first and are then frozen. Separate communication/fusion
  heads train against future-position error through the common frozen head.
  Hidden-object errors have twice the weight of visible-object errors.
- Fusion changes object predictive states **for the current tick's forecast**.
  It is not fed back into the next local GRU update.
- B6 uses sender object states and a delivered 16-value receiver context to select
  one object. It encodes an 8-value learned message. Selection uses a
  straight-through softmax/argmax during training and hard selection at inference.
  Arbitrary learned dimensions have no assigned physical meanings.
- Context contains receiver ego state, first-horizon predictions, visibility bits
  and causal track ages. There is no ground-truth receiver-state oracle.
- Structured tracks estimate velocity causally from successive visible positions.
  They do not read simulator ground-truth pedestrian velocity.

Baselines and their preliminary recorded results are:

| Method | Message | Total application bytes/tick | Complementary-subset ADE (m), mean ± sample SD |
|---|---|---:|---:|
| B0 | No communication; separately trained receiver-only refinement | 0 | 1.411 ± 0.013 |
| B1 | Raw sender observation, 16 float32 values | 71 | 1.042 ± 0.075 |
| B2 | Causal object tracks, 18 float32 values | 79 | 0.864 ± 0.135 |
| B3 | All three object predictive states, 48 float32 values | 199 | 1.375 ± 0.107 |
| B4 | Learned unconditioned bottleneck, 8 float32 values | 39 | 1.361 ± 0.080 |
| B5 | Selected causal innovation, 6 float32 values, plus receiver context | 102 | 0.723 ± 0.069 |
| B6 | Learned receiver-conditioned selected-object message, 8 float32 values, plus context | 110 | 1.391 ± 0.067 |

Application packets have a 7-byte header; receiver context costs another
`7 + 16*4 = 71` bytes each tick. These are serialized application bytes, not
measured airtime, energy, IP overhead, or radio performance. B4 and B6 match
**forward** payload, not total exchange cost. B4 and B6 also differ in encoder
architecture and selection, so their difference does not isolate conditioning.
Every receiver-side fusion head can use its own local context. B4 does not
deliver that context to its sender. An additional context charge assigned to B4
is accounting only; no second B4 sender consuming delivered context was run.

Protocol: seeds 0, 1, 2; 96 episodes of 24 ticks each; timestep 0.25 s. Episode
indices 0:57 train, 57:76 validate/select checkpoints, and 76:96 test. Metrics are
ADE (Euclidean error averaged over the three future horizons), FDE at 2 s, and
coordinate MAE, all in metres. The complementary subset is **B sees / A cannot
see**, determined from visibility, not prediction quality. All/hidden/visible
subsets and scenario controls are also reported. Training uses 40 local-model
epochs and 80 communication epochs, Adam at learning rate 0.003.

The initial result is negative for our tested adaptive-selection hypothesis:
B6 is worse than B4 on complementary ADE in all three runs. Its selector
collapses to one fixed object slot within each run. Zeroed/shuffled messages and
shuffled sender-side receiver context degrade B6, which supports information use
but does **not** establish successful dynamic selection or learned superiority.
Three seeds permit descriptive summaries only. Treat all numbers above as
**supplied local preliminary evidence, not independently verified by you**.

A Three.js viewer inspects recorded learned outputs; another mode is a purely
conceptual animation. Neither is a simulator, training result, or proof of method
quality. An older cooperative-tracking lane remains separate. The paper draft
explicitly leaves external-data, robustness, calibration and larger controlled
studies unfinished. Do not combine those historical results with this table.

If repository access becomes available, useful anchors are:

```text
docs/paper/paper.qmd
docs/research/related_work.md
experiments/vehicle_predictive/results.json
configs/communication/vehicle_predictive.yaml
src/predictive_comm/envs/neighborhood.py
src/predictive_comm/vehicle_data.py
src/predictive_comm/world_models/vehicle.py
src/predictive_comm/evaluation/vehicles.py
```

## 2. Research questions you must answer

1. **Closest prior formulations:** Who already studies exchanging predictive
   states, beliefs, innovations, trajectories or future-relevant representations?
   Distinguish genuinely temporal prediction from single-frame feature fusion.
   Do not require authors to use our exact phrase to count as relevant.
2. **What is communicated:** Raw observations, object tracks, residuals,
   uncertainty, BEV/spatial features, recurrent states, selected tokens, plans,
   or latent messages? What is gained and lost with each interface?
3. **Who/what/when selection:** How are receiver needs estimated? What requests,
   handshakes, confidence maps, shared priors, acknowledgements or sender-side
   receiver models are assumed? How much do those inputs cost and age?
4. **Prediction and fusion:** Does communication update a persistent belief or
   only a current decoder? How are future horizons, actions, uncertainty,
   timestamps, object association, coordinate transforms and latent alignment
   handled? Can the same head compare before and after without unfair retraining?
5. **Learning mechanism:** What objective and gradient path teach message content
   and selection? How do discrete selection, freezing, pretraining, imitation,
   RL or auxiliary supervision affect behavior? What evidence addresses collapse?
6. **Classical alternatives:** What can distributed filtering, innovation-based
   estimation, covariance intersection, event-triggered estimation, value of
   information or age of information contribute? Explain common-information and
   correlation/double-counting issues, and when their assumptions actually apply.
7. **Credible utility and cost:** Which studies demonstrate benefit against
   strong causal structured baselines under comparable information, training and
   communication budgets? Separate bytes, frequency, airtime, latency, energy,
   reliability and compute; never infer one from latent dimensionality alone.
8. **Our negative result:** Which evidence-backed explanations and diagnostic
   experiments could distinguish selector collapse, a weak local predictor,
   fixed-slot shortcuts, optimization mismatch, useless context, training-budget
   effects, or a task where explicit tracks simply suffice?
9. **Practical transfer:** Which ideas are worth testing now in a small vector
   fixture, and which require real sensor data or a substantially different task?
   What would falsify each proposed benefit?

## 3. Search strategy and evidence standards

Search multiple research lineages rather than only popular V2X papers:

- cooperative perception **and motion forecasting** / collaborative tracking;
- communication-aware distributed estimation and networked control;
- task-/receiver-oriented communication and value-of-information selection;
- learned multi-agent communication with predictive or belief-state objectives;
- temporal world models, object-centric predictive states and heterogeneous
  representation alignment;
- semantic communication/rate-distortion only when its actual distortion target
  and channel assumptions connect to future physical-state prediction.

Use terminology variants, backward citations and forward citation tracing.
Start with V2VNet, Where2comm, Who2com, When2com, V2X-ViT and OPV2V, but do not
limit the review to them or assume they all maintain world models. LeCun's world
model proposal and V-JEPA are representation context, not automatically
communication methods. Find newer relevant studies through your actual search
date and older foundational methods needed to understand them.

Provide a brief search log: search date, venues/indexes, query families,
inclusion/exclusion rules, and coverage limitations. Select roughly **8–12
mechanism-level deep dives** based on relevance and evidence quality, with a
compact broader map. This is a target, not a quota: prefer a smaller well-supported
analysis to fabricated depth. Include at least one strong classical approach
and one close joint-perception/prediction approach if accessible.

Use paper full texts, appendices, official author/project repositories and
dataset documentation as primary evidence. Abstracts and surveys help discovery,
but cannot substantiate implementation details they omit. Label peer-reviewed
work, preprints, position papers and repositories separately. Record original
publication and inspected-version dates; distinguish newer updates from older
results. Do not invent citations, code paths, benchmarks, licenses or tensor sizes.

For substantive claims, cite the specific primary source and, where possible,
section/equation/table or pinned file/function. Explicitly separate:

- **Reported evidence** — what the paper/code actually states or demonstrates.
- **Your inference** — what follows under stated assumptions.
- **Proposed project experiment** — an untested transfer hypothesis.
- **Unknown/not reported** — information you could not verify.

Code availability is not reproduction. A public repository is not automatically
permissively licensed. Verify code, weights and dataset terms separately; missing
license means unresolved permission, not permission to copy. Do not treat
cross-paper scores on different datasets/splits as a shared leaderboard.

## 4. Required mechanism-level deep-dive card

For each selected method, explain:

1. Citation, primary links, version/status, and why it is relevant.
2. The physical prediction/perception task, agents, observations and information
   boundary. Identify privileged training signals versus deployable inputs.
3. A causal data-flow diagram and the main equations. Define symbols; give tensor
   shapes when reported, and mark reconstructed shapes as inference.
4. The temporal state: what is remembered, what is predicted, and whether this is
   actually a world-model/estimation method or only feature fusion.
5. The exact message interface: content, recipient, selector/trigger, receiver
   context provenance, timestamps and serialization assumptions.
6. Fusion and recurrence: where a message enters; whether it affects later state;
   treatment of shared observations/correlated evidence and coordinate alignment.
7. Training recipe: learned/frozen components, losses, supervision, gradient
   routes through selection/channel/fusion, and train–inference differences.
8. Evaluation: target, units, splits, baselines, message/context cost, uncertainty,
   ablations, failure cases and what the results do **not** establish.
9. Reproduction/reuse: official code entry points if inspected, data/checkpoints,
   licenses, reported compute, missing pieces and integration burden. State
   whether you inspected code, only read the paper, or executed anything.
10. Transfer verdict: what to borrow conceptually, what infrastructure to reuse
    lawfully, what not to import, and the smallest testable adaptation here.

For at least three particularly relevant methods, walk through a concrete
**A-is-occluded / B-observes-hidden-motion** example: what each side knows, what
travels in each direction, how the receiver forecast changes, and which extra
assumptions are needed. Label these adapted explanations, not published results.

## 5. Required synthesis and project recommendations

Do not end with “use a transformer” or “collect more data.” Produce a ranked,
evidence-linked transfer ledger with these fields:

```text
Idea / supporting methods / mechanism / applicable assumptions
Expected benefit (hypothesis, not a promise)
Smallest implementation change / required data or labels
Baseline and confound controls / measured resource
Success criterion / falsification or stopping criterion
Cost, license and feasibility / priority: now, later, or reject
```

Recommend **at most three immediate experiments**, each specifying one primary
hypothesis, fixed target/subsets/horizons, train/validation/test isolation,
controls, seed strategy, bytes/context accounting and a decision rule defined
before looking at test results. Cover our selection-collapse question without
assuming conditioning is the cause or adding auxiliary supervision for free.
Distinguish a diagnosis from a performance improvement and from an external
validity test. Match architecture, information and training budget where a
single-factor claim requires it; identical forward bytes alone is insufficient.

Discuss whether to retain the current frozen two-stage setup, feed fused state
back into the GRU, compare an estimator/innovation baseline, or move toward
sensor-level data. For each, give the condition that would justify the added
complexity. Do not assume JEPA, a large visual backbone, CARLA, MARL, quantization
or a new simulator is necessary. Identify what established infrastructure would
let us avoid writing, while keeping the communication question understandable.

Finally, audit our manuscript framing: nearest prior art, claims that should be
weakened, limitations that should be added, what belongs in **TO BE FILLED**, and
what evidence would support stronger claims. Do not manufacture a novelty gap.

## 6. Final report structure

Deliver one coherent Markdown report in this order:

1. **Executive answer:** the closest research lines, strongest takeaways, current
   design weaknesses, and three most useful next actions.
2. **Scope and search log:** cutoff date, methodology and unresolved coverage.
3. **Conceptual map:** terminology, distinctions and an end-to-end information
   flow accessible to the author's background.
4. **Comparison matrix:** task/temporal state/message/receiver context/fusion/
   cost/baselines/evidence maturity; keep cells concise and cite sources.
5. **Mechanism-level deep dives:** the cards and concrete adapted examples above.
6. **Cross-paper deductions:** agreement, disagreements, conditional conclusions,
   and misleading comparisons. Label evidence versus inference.
7. **Diagnosis of our preliminary results:** competing explanations and tests,
   including reasons explicit structured messages may legitimately win.
8. **Transfer ledger and three immediate experiments:** with stopping criteria.
9. **Reusable infrastructure and license/resource audit.**
10. **Manuscript implications and open questions.**
11. **References and evidence audit:** complete citations and links; list critical
    facts not verified and which conclusions depend on them. Include verified
    BibTeX for the closest works if space permits.

Keep the narrative technical, readable and specific. Define unfamiliar terms on
first use. Prefer equations plus traced inputs/outputs over marketing language.
Use tables to compare, not to conceal missing mechanism detail. The final report
must help us understand and design a better controlled experiment—even if its
recommendation is to simplify the learned system or stop pursuing a hypothesis.
