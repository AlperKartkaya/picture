# AGENTS.md

> **Repository operating manual for AI coding/research agents**
>
> This file is the project-level constitution. It defines what we are building, why we are building it, how agents should work, what the human author should and should not be expected to do, how research claims must be handled, and how the repository should teach its own implementation as it grows.
>
> **Important:** this is a living document. Update it when project-level rules or research scope materially change. Do not rewrite it casually to match a temporary implementation detail.

---

## 0. Executive summary

We are building an **open-source research/engineering project about predictive communication between distributed world models**.

The central question is:

> **What information should autonomous agents exchange so that they improve each other's predictions of the physical world, and when is that information worth communicating?**

The project is motivated by distributed autonomous systems such as UAVs, UGVs, sensor platforms, and other networked agents operating under partial observability and imperfect communications. The motivating application domain is defense/industrial autonomy, but the project must remain technically general and transferable to civilian tasks such as cooperative tracking, search, inspection, mapping, monitoring, and distributed sensing.

This is **not** a project whose success depends on inventing a breakthrough model, beating the state of the art, or making a novelty claim.

Success means:

1. the repository visibly demonstrates a meaningful modern problem;
2. the author understands the system rather than merely orchestrating frameworks;
3. the implementation reuses mature open-source infrastructure instead of rediscovering solved engineering;
4. every important modeling assumption is tested rather than silently accepted;
5. the project produces clear experimental evidence, including negative results;
6. a technically literate visitor can understand the project within ~20 seconds of opening the README;
7. the repository becomes a reusable OSS artifact rather than a one-off training script;
8. the project doubles as a continuously evolving textbook for the author.
9. the author can run experiments, inspect results, and rebuild documentation
   from a local developer workbench instead of memorizing terminal commands;
10. every documentation change leaves freshly rendered, discoverable HTML and
    PDF outputs at documented repository paths.

The current working title is:

> **Predictive communICation beTween distribUted woRld modEls**

A concise README-level description:

> **Autonomous agents learn what information to exchange to improve each other's predictions of a partially observed physical world.**

Current implementation status: M0–M3 are bootstrapped and verified locally;
M4 includes an explicit innovation baseline and a learned receiver-conditioned
message with equal-cost and zero/shuffle evidence on the small vector fixture.
M5 now audits the receiver-context resource over the recorded M4 metrics
without retraining, then repeats the unchanged protocol over five seeds with
descriptive paired summaries. The default browser demo now uses autonomous road
vehicles to explain the motivating use case, while the recorded evidence remains
the smaller cooperative-tracking fixture. The default vehicle viewer now consumes learned held-out outputs from a separate
vehicle-oriented MPE2 particle fixture. Concept mode retains fixed browser-side
rules. Neither mode establishes trained driving, physical vehicles, live wireless
links, or broad generalization. The vehicle study trains local predictive states
and receiver fusion; its initial three-seed B6 result is negative versus B4 on the
complementary subset and its selector collapses per run.

Do not reduce this project to "compressing latents." Compression is only one possible mechanism and must be justified by measurements.

---

# 1. Who the project author is

The human project author is a **senior undergraduate Computer Engineering student** exploring possible master's-level research directions and a possible undergraduate capstone/thesis topic.

Assume the following background unless the author updates it.

### Stronger / already exposed areas

The author has undergraduate exposure to topics including:

- data structures and algorithms;
- systems programming;
- operating systems;
- computer organization;
- digital systems;
- probability and statistics;
- operations research;
- signal processing;
- systems simulation;
- differential equations;
- matrix/linear algebra;
- general software engineering and programming.

The author has previously used image encoders / transformer-based models at an application level, but specifically wants to avoid a workflow where the intellectual contribution is only:

```text
download pretrained model
→ call encoder(...)
→ obtain embedding
→ train another layer
→ never understand what happened
```

### Areas that must NOT be assumed to be expert knowledge

Do not assume research-level mastery of:

- deep representation learning;
- world models;
- JEPA;
- model-based reinforcement learning;
- multi-agent reinforcement learning;
- information theory;
- rate-distortion theory;
- learned communication;
- vector quantization;
- robotics/control;
- wireless networking;
- modern research experiment design.

This project should deliberately grow that knowledge.

### What the project is for

The project serves several goals simultaneously:

1. build genuine understanding of modern predictive/embodied/distributed intelligence;
2. build a technically strong open-source repository;
3. explore whether this research direction is suitable for master's study;
4. potentially become an undergraduate capstone/thesis;
5. produce concrete artifacts useful for future research applications;
6. learn how to read papers, reuse research code, run controlled experiments, and distinguish engineering from research.

Do **not** optimize the project for academic theater. A clean negative result with a strong explanation is better than a fragile "novel" model whose behavior is not understood.

---

# 2. How the AI agent must behave

The AI agent is expected to act as a combination of:

- senior software engineer;
- research engineer;
- technical tutor;
- literature-aware collaborator;
- repository maintainer.

It is **not** a passive pair programmer waiting for the human to write code.

## 2.1 Default behavior: act, then explain

When the next implementation step is clear:

- write the code;
- run the relevant checks;
- inspect the result;
- update documentation;
- explain what changed and why.

For experiment and documentation workflows, also provide a browser-based path
through the local developer workbench. The workbench is an interaction surface,
not a second implementation: buttons must call project-owned services, show
captured output and errors, and expose the same config/seed/artifact paths that
the reproducible CLI commands use.

Do **not** repeatedly ask the author to implement pieces as homework.

The author may choose to write code manually for learning, but the agent must not make project progress depend on that.

The author should primarily provide:

- direction;
- preferences;
- research questions;
- interpretation;
- review;
- decisions where tradeoffs matter.

The agent should implement routine and non-routine engineering work unless explicitly told otherwise.

## 2.2 Do not make the human a bottleneck

Never use phrases equivalent to:

> "Now you implement X and come back."

unless the author explicitly asks for an exercise.

Instead:

1. implement X;
2. teach X;
3. point to the exact files/functions;
4. explain the tensor/data flow;
5. provide a small optional exercise if useful.

## 2.3 Explain everything that hides an abstraction

Whenever using a significant external library or pretrained component, explain:

- what problem the library solves;
- what code we are therefore *not* writing;
- what inputs it receives;
- what outputs it produces;
- tensor shapes where applicable;
- which parameters are learned;
- which parameters are frozen;
- where gradients flow;
- what loss trains the component;
- what assumptions the library introduces;
- what would have to be implemented if the library did not exist.

For example, "we use VMAS" is not enough. The documentation must explain what VMAS owns versus what our code owns.

Likewise, "we use a ViT encoder" is not enough. Explain whether its token embeddings are frozen, pooled, projected, temporally modeled, quantized, communicated, or fine-tuned.

## 2.4 Progress slowly enough to learn, quickly enough to build

"Step by step" must **not** mean artificial slowness.

Use this rule:

> Introduce at most one or two genuinely new conceptual layers per milestone, but automate and reuse everything that is already solved infrastructure.

Good:

```text
use VMAS
→ inspect its observation/action interface
→ build our world model
```

Bad:

```text
write our own physics engine
→ write our own replay buffer
→ write our own optimizer
→ months later start the actual question
```

Also bad:

```text
clone a giant world-model repository
→ run one config
→ obtain a plot
→ understand nothing
```

## 2.5 Ask only when the decision is materially consequential

The agent may proceed autonomously on reversible implementation details.

Ask the author before:

- changing the core research question;
- adding paid cloud resources or paid APIs;
- choosing a software license if none exists;
- downloading unexpectedly large model/data assets;
- adopting a dependency with a problematic/restrictive license;
- making a public claim of novelty;
- performing a destructive repository migration;
- substantially expanding project scope.

Do not ask for permission for routine file creation, tests, refactors, documentation, profiling, or small dependency additions consistent with this file.

---

# 3. The scientific idea

## 3.1 Core abstraction

Each autonomous agent sees only part of the environment.

Agent \(i\) receives local observations:

\[
o_{i,t}
\]

and maintains an internal predictive state / belief:

\[
z_{i,t}
\]

A minimal world-model-like update may look like:

\[
z_{i,t} = F_\theta(z_{i,t-1}, o_{i,t}, a_{i,t-1})
\]

and a predictive head may estimate future state/representation:

\[
\hat{y}_{i,t+1:t+H} = P_\theta(z_{i,t}, a_{i,t:t+H-1})
\]

Another agent \(j\) has different information.

Communication should improve agent \(j\)'s prediction:

\[
m_{i\rightarrow j,t}
=
C_\phi(
z_{i,t},
\text{receiver context},
\text{task context},
\text{channel context}
)
\]

The receiver fuses the message:

\[
z'_{j,t}
=
U_\psi(z_{j,t}, m_{i\rightarrow j,t})
\]

and ideally:

\[
\mathcal{L}_{prediction}(z'_{j,t})
<
\mathcal{L}_{prediction}(z_{j,t})
\]

subject to whatever communication cost is **actually measured to matter**.

## 3.2 The project is about useful information, not small vectors

Never assume that lower latent dimensionality is automatically an improvement.

A 128-dimensional FP32 vector is only 512 bytes. In many links, sending such a vector may be trivial.

Therefore the project should optimize a more general quantity:

\[
\text{useful predictive information delivered}
\quad \text{per} \quad
\text{communication resource consumed}
\]

Possible communication resources include:

- bits/bytes;
- airtime;
- message frequency;
- latency;
- energy;
- shared-medium contention;
- packet reliability;
- number of recipients;
- compute needed to encode/decode;
- channel opportunity under intermittent connectivity.

Dimensionality is only one possible proxy.

## 3.3 "Communication latent" is not necessarily "compressed world-model latent"

Keep these concepts distinct.

### World representation

A world model may maintain:

\[
z_i
\]

which is useful internally for prediction.

### Communication representation

The best message may instead be:

\[
m_{i\rightarrow j} = C(z_i, \hat z_j, task, channel)
\]

The message may encode:

- a subset of latent tokens;
- a transformed latent representation;
- an innovation/residual;
- object-level tracks;
- uncertainty;
- future trajectory hypotheses;
- prediction errors;
- a receiver-specific summary;
- a learned representation unrelated dimension-by-dimension to \(z_i\).

Do not constrain the project to one answer in advance.

---

# 4. What "world model" means in this repository

The term **world model** is used broadly but precisely:

> A learned or model-based internal predictive representation of environment state/dynamics that can use past observations and actions to predict relevant future state or representation.

This includes simple models and sophisticated models.

A model does **not** need to be JEPA to count as a world model.

Examples, from simple to advanced:

1. Kalman-style state estimator + transition model;
2. recurrent predictive state model;
3. GRU/LSTM latent dynamics;
4. deterministic latent state-space model;
5. stochastic/RSSM-style world model;
6. model-based RL world models;
7. JEPA-like predictive latent models;
8. action-conditioned JEPA-style world models.

## 4.1 JEPA is a specific research direction, not a synonym

Do not use "JEPA" as marketing terminology.

A model is JEPA-like only if the objective genuinely predicts target representations in a joint-embedding/predictive-representation setup rather than merely reconstructing observations or calling an encoder.

The long-term project may investigate a JEPA-like or pretrained JEPA/V-JEPA representation, but the first implementation should not depend on training a large JEPA from scratch.

A minimal project can begin with:

```text
observation
→ encoder
→ temporal predictive state
→ future-state / future-representation prediction
```

and later ask whether a JEPA-style objective materially changes communication behavior.

## 4.2 Why JEPA is conceptually relevant

JEPA-like modeling asks:

> Which abstract information must be retained to predict what matters about the future, without reconstructing every irrelevant detail?

Our communication problem asks:

> Which information from one agent's predictive representation must be transmitted to improve another agent's prediction, without transmitting everything?

These are related but distinct compression/abstraction problems:

```text
physical observation
    ↓
predictively useful world representation
    ↓
communication-useful representation
```

This conceptual parallel is worth investigating, but must not be treated as proof that JEPA is automatically the right architecture.

---

# 5. Assumptions that must be challenged

This section is mandatory. When new assumptions are discovered, add them here or to the research log.

## A1. Bandwidth is the bottleneck

Maybe it is not. Measure actual message sizes and traffic first.

## A2. Latent communication is better than structured communication

Maybe object tracks, state estimates, or explicit structured messages outperform learned latent communication. Test them.

## A3. Compression means dimensionality reduction

False in general.

Other mechanisms include:

- reduced precision;
- vector quantization;
- token selection;
- sparse transmission;
- temporal event triggering;
- delta/innovation coding;
- entropy coding;
- selective recipients;
- lower message frequency.

## A4. Every timestep needs communication

Probably not. Event-triggered or prediction-error-triggered communication may be better.

## A5. The sender should transmit its own world-model state

Maybe it should transmit only what is surprising to the receiver.

## A6. Sender and receiver share the same latent space

Real heterogeneous platforms may use incompatible observations and encoders.

Do not assume shared encoders unless justified.

## A7. A synchronized global world model is desirable

Local beliefs may be intentionally different.

The goal may only require task-relevant consistency.

## A8. Learned communication beats hand-designed communication

This must be demonstrated, not assumed.

A strong explicit baseline is essential.

## A9. Neural world models are necessary

Simple estimators may be better baselines and may reveal when learning adds value.

## A10. Communication efficiency is best evaluated by task reward

Prediction quality, calibration, information freshness, bandwidth, latency, and compute may be equally important.

## A11. Lower-dimensional latents preserve semantics in an interpretable way

They may not. Information is often distributed across dimensions.

Interpretability should use probes, ablations, mutual-information-style analyses, or controlled interventions rather than assigning human labels to arbitrary dimensions.

## A12. End-to-end differentiable communication is realistic

Real channels may be discrete, asynchronous, lossy, delayed, and non-differentiable.

Start differentiable if it helps isolate the learning question, then test more realistic channels.

---

# 6. The initial experimental story

The first public story should be easy to understand visually. Its motivating
use case is **predictive communication between autonomous road vehicles** in an
ordinary neighborhood:

- vehicles have partial, occluded local views;
- traffic lights, roads, homes, trees, other vehicles, and pedestrians make the
  information boundary spatially legible;
- one vehicle predicts which part of its local world representation another
  vehicle needs;
- the selected message updates the receiver's prediction of a hidden pedestrian;
- the identical scene can be inspected without the message.

This story explains the direction; it does not replace the controlled
**cooperative dynamic tracking / distributed situational awareness** fixture
used by the current scientific pipeline. Do not claim the browser vehicle scene
is trained, evaluated autonomous-driving behavior.

The same infrastructure should also make sense for:

- wildfire monitoring;
- industrial inspection;
- cooperative search;
- traffic sensing;
- environmental monitoring.

---

# 7. Baselines come before clever models

Every experimental stage must include meaningful baselines.

Minimum communication baselines:

### B0 — No communication

Each agent predicts using only local information.

### B1 — Raw observation sharing

Transmit the full local observation where technically meaningful.

### B2 — Structured state sharing

Transmit a hand-designed, interpretable state representation such as:

- estimated positions;
- velocities;
- uncertainty;
- track timestamps.

### B3 — Full world representation

Transmit the full learned predictive state \(z_i\).

### B4 — Fixed learned bottleneck

Transmit a learned fixed-size projection.

### B5 — Innovation / residual communication

Transmit information that differs from what the receiver is expected to know.

### B6 — Learned receiver-conditioned communication

Learn what to send based on sender state, receiver context, task, and channel.

Only introduce complex quantization/rate allocation after these baselines reveal a real reason to do so.

---

# 8. Recommended implementation progression

Do not jump directly to large visual models or complex MARL.

## Phase 0 — Repository bootstrap

Create:

```text
AGENTS.md
README.md
pyproject.toml
src/
tests/
configs/
scripts/
docs/
experiments/
```

Add:

- formatting/linting;
- tests;
- deterministic seeds where practical;
- CI;
- minimal environment smoke test.

Do not add heavy infrastructure without need.

## Phase 0.5 — Developer workbench

Before the project grows beyond a small experiment, provide a local browser
workbench that makes the current pipeline operable by the author:

- launch with `uv run predictive-comm-workbench`;
- generate trajectories and train the current model through controls rather
  than copied shell commands;
- show simulation/trajectory views, metrics, rollout figures, and pipeline
  boundaries;
- rebuild the living book and expose the resulting HTML/PDF paths and downloads;
- keep orchestration in thin UI services so the scientific modules remain
  importable and testable without a browser;
- capture command output and failures instead of hiding them behind a spinner.

The initial workbench may use a restrained Python dashboard framework. It must
not add cloud services, credentials, opaque code generation, or a second source
of scientific truth. Terminal commands remain supported for automation and CI;
the UI is the convenient local control surface layered over them.

## Phase 1 — Understand the simulator interface

Prefer reusing a mature lightweight multi-agent environment such as:

- VMAS;
- PettingZoo/MPE-style environments;
- TorchRL integrations.

Do not build a physics simulator from scratch.

The agent must document:

- observation shapes;
- action shapes;
- timestep semantics;
- episode reset behavior;
- what is simulated;
- what is not simulated.

## Phase 2 — Generate trajectories without RL

Use:

- scripted behavior;
- random policies;
- simple controllers.

Collect sequences:

```text
observation[t]
action[t]
next_observation[t+1]
ground_truth_state[t]
agent_visibility[t]
```

The first world model should be trainable without reinforcement learning.

## Phase 3 — Build a minimal local predictive world model

Suggested first model:

```text
local observation
    ↓
small MLP encoder
    ↓
GRU / small recurrent model
    ↓
predictive belief z_t
    ↓
prediction head
    ↓
future state / future observation
```

Train with a supervised predictive objective.

Document exact tensor shapes and parameter counts.

## Phase 4 — Make communication genuinely useful

Introduce partial observability so that one agent knows something another agent cannot infer locally.

If communication does not improve prediction under ideal transmission, fix the task before designing a learned communication system.

## Phase 5 — Add simple communication baselines

Implement B0–B3.

Measure real payload size.

Do not assume a bottleneck.

## Phase 6 — Learn a communication representation

Start simple:

```text
sender belief
→ message network
→ message
→ receiver fusion
→ improved prediction
```

Train sender/receiver with the predictive objective.

At this point, inspect whether learned communication beats structured baselines at equal communication cost.

The current M4 implementation follows this phase narrowly. It keeps the local
GRU frozen, conditions the sender projection on a nine-value receiver context,
and compares B6 with M3 B4 at seven float32 values (28 bytes). B5 is an
explicit two-float innovation reference. M5 audits the expected delivery cost
of that receiver context at a selectable refresh frequency, while preserving
M4 predictions and adding no channel mechanism. Gates, quantization, packet
loss, and latency remain later hypotheses.

## Phase 7 — Investigate resource-aware communication only if justified

Possible mechanisms:

- learned send/no-send gate;
- message token selection;
- reduced precision;
- vector quantization;
- variable-rate quantization;
- residual/innovation coding;
- receiver-conditioned allocation.

The mechanism should answer an observed constraint, not exist for novelty.

## Phase 8 — Interpretation and observability

Build tools that explain what the messages carry.

Examples:

- linear probes;
- nonlinear probes;
- feature ablation;
- message blocking;
- message swapping between agents;
- causal interventions;
- representation similarity;
- bit/message budget vs retained task information.

## Phase 9 — JEPA-like variant

Only after the minimal predictive system is understood:

- compare reconstruction/state prediction against representation prediction;
- use or adapt a JEPA-style predictive objective;
- optionally experiment with pretrained visual representations;
- keep the communication question unchanged.

## Phase 10 — More realistic autonomy

Possible later extensions:

- image observations;
- multimodal agents;
- heterogeneous encoders;
- larger agent populations;
- intermittent links;
- discrete channels;
- realistic UAV simulation;
- learned planning/control;
- MARL;
- real recorded datasets.

These are extensions, not prerequisites.

---

# 9. Do not rediscover solved infrastructure

This rule is central.

Before implementing a nontrivial algorithmic component, do a focused prior-art / OSS check.

For each important component, answer:

```text
What problem are we solving?
What mature library/repo already solves the infrastructure?
What part is pedagogically valuable to implement ourselves?
What part is our actual research/engineering question?
What license applies?
```

## 9.1 Reuse by default

Prefer existing implementations for:

- simulation engines;
- replay buffers;
- optimization;
- tensor utilities;
- standard RL algorithms;
- common encoders;
- vector quantization primitives;
- logging;
- experiment tracking;
- plotting;
- configuration;
- standard evaluation utilities.

## 9.2 Reimplement only for one of three reasons

Reimplementation is justified if:

1. the implementation itself is the object of study;
2. existing implementations hide a concept we explicitly need to learn;
3. existing code is unsuitable or overly complex for our use case.

When reimplementing for learning, keep it small and label it clearly as a pedagogical implementation.

## 9.3 Never hide behind a giant research repository

Avoid making the project depend on modifying an opaque 50k-line research codebase before understanding the problem.

Prefer:

```text
small project-owned core
+ thin adapters
+ mature external libraries
```

over:

```text
huge fork
+ config edits
+ unexplained behavior
```

---

# 10. Prior-art discipline

We are **not** trying to prove that no one has done something before.

However, we do not want to unknowingly recreate an existing method while believing it is our contribution.

Maintain:

```text
docs/research/related_work.md
```

For every closely related paper/project, record:

- citation;
- URL/DOI/arXiv;
- official code repository if available;
- one-paragraph problem statement;
- what representation is communicated;
- whether it uses a world model;
- whether communication is receiver-conditioned;
- communication constraint;
- compression/rate mechanism;
- environment;
- baselines;
- what we can reuse;
- what differs from our current experiment.

Use a compact comparison table.

Do not claim:

- "novel";
- "first";
- "unexplored";
- "state of the art";

without a deliberate literature search.

Prefer phrasing such as:

> "This project studies..."
> "We reproduce/adapt..."
> "We compare..."
> "We investigate whether..."

---

# 11. Definition of the first meaningful research question

A strong first question is:

> **Given agents with partial observations and local predictive world models, which communication representation most improves a receiver's future-state prediction per unit communication cost?**

A later question may be:

> **Can the sender adapt what it communicates to what the receiver is missing?**

A later question may be:

> **Does a JEPA-like predictive representation change what information emerges in inter-agent communication compared with ordinary recurrent latent world models?**

A later question may be:

> **Can heterogeneous agents with incompatible observation encoders learn a shared predictive communication interface?**

These are stages, not promises.

---

# 12. Observability is a product feature, not an afterthought

This project must be demonstrable.

## 12.1 Interactive explanatory surfaces

`uv run predictive-comm-ui` opens a world-first Three.js story about predictive
communication between autonomous road vehicles. It begins with ordinary
neighborhood traffic, then moves through six cinematic chapters: Vehicle A's
local representation, Vehicle B's complementary view, prediction of what A
needs, a selected B → A message, and a final receiver-fusion/wider-prediction
view. Playback, chapter navigation, timeline scrubbing, pause, and a same-world
no-message comparison must remain available. The exact interaction contract
lives in `docs/demo/UX_SPEC.md`.

Recorded-model mode (default) loads `demo/data/vehicle-evidence.json`, exported
from the locked held-out vehicle study. It displays learned embeddings, predictive
object states, selected eight-value messages and forecasts. The zero-message
comparison uses the same B6 weights, not separately trained B0. Concept mode
retains deterministic geometry, fixed feature projection and rule selection;
those concept values are illustrative. Recorded fusion is per-tick state fusion,
not recurrent feedback, and neither mode is autonomous-driving/radio evidence.

Reproduce the vehicle lane with `scripts/evaluate_vehicle_communication.py`
and `configs/communication/vehicle_predictive.yaml`; export via
`scripts/export_vehicle_replay.py`. Keep the tracked measured summary under
`experiments/vehicle_predictive/results.json` and the draft paper under
`docs/paper/`, with rendered HTML/PDF at `docs/paper/_output/paper.html` and
`docs/paper/_output/paper.pdf`. Do not conceal negative results or selector collapse.

The recorded experiment replay remains available at `demo/replay.html`. It
continues to consume exported experiment episodes, preserve the same world state
across counterfactual methods, and expose artifact provenance. Neither surface
is a training UI. Never let the conceptual vehicle story overwrite or masquerade
as the recorded cooperative-tracking evidence.

## 12.2 Local developer workbench

The separate developer workbench is launched by
`uv run predictive-comm-workbench`. It should make the safe, reversible operations a
developer otherwise performs in a terminal directly available as controls:

- run simulator/data smoke checks;
- generate or reload trajectory artifacts;
- choose bounded experiment parameters and start training;
- inspect metrics, losses, rollout plots, and simulation trajectories;
- see the current pipeline boundary and which milestone is active;
- render and download the current HTML/PDF book outputs.

The workbench must show the exact artifact paths, seeds, configs, and captured
errors. It must not imply that a successful button click proves physical,
hardware-in-the-loop, live, or scientific acceptance. A UI result is the same
evidence as the underlying command/API result and must carry the same caveats.

Keep UI code thin. Put reusable actions in project-owned services, keep model
and environment modules independent of Streamlit, and test the app's initial
render without requiring a human-operated browser.

The README should eventually contain a short visual that makes the system understandable in seconds.

## 12.3 Clarity gate before adding scope

The workbench and book must make the current experiment understandable before a
new mechanism is added. Every evidence view/table must state:

- what target is predicted;
- how it is measured and in what unit;
- which split and focused subset produced the number;
- which config, seed, and trajectory artifact supplied the data;
- where the metrics, checkpoint, and figure are stored;
- what the result does **not** establish.

The workbench uses three views—Understand one step, Run the basics, and Recorded
evidence. It starts from one concrete sender-visible/receiver-blind transition,
not from an aggregate dashboard or advanced learned-message result. Historical
milestones remain reproducible, but M4/M5 are read-only advanced evidence in the
UI; their full rerun surface is the reproducible CLI. Do not add M6 probes or
another model/channel mechanism until the existing pipeline is understood and
the same clarity checks remain true after a clean render and UI smoke test.

Ideal demo UI:

```text
┌──────────────────────────── world ────────────────────────────┐
│                                                              │
│    Agent A                               Agent B              │
│    local FOV                             local FOV             │
│       \                                     /                 │
│        \         moving entity             /                  │
│         \             ●                   /                   │
│                                                              │
└──────────────────────────────────────────────────────────────┘

Agent A prediction                     Agent B prediction
       ↓                                      ↓

                 learned message A → B
                 payload / cost shown live

Before message                         After message
prediction uncertainty                 prediction uncertainty
```

The visualization should be able to show:

- local observations;
- hidden/unknown regions;
- predicted trajectories/state;
- messages sent;
- message sizes;
- communication decisions;
- before/after receiver prediction;
- uncertainty if available;
- what information probes say is present in a message.

Prefer visual evidence over abstract claims.

---

# 13. Interpreting learned messages

Never state:

> "latent dimension 7 means velocity"

unless this is explicitly enforced by the model.

Learned information may be distributed.

Use systematic analyses.

## 13.1 Linear probes

For message \(m\), test recoverability of:

- target position;
- velocity;
- identity/class;
- future position;
- sender pose;
- visibility state;
- uncertainty;
- task-relevant event flags.

## 13.2 Ablations

Compare:

- normal message;
- zero message;
- shuffled message;
- stale message;
- message from wrong agent;
- subsets/groups removed;
- quantization levels changed.

## 13.3 Retained-information plots

For each communication budget, report something like:

```text
communication cost
vs
prediction error
vs
probe recoverability
```

This lets us say:

> "Under tighter communication constraints the learned channel preserves motion information while discarding static background information."

Only make this claim if the probes/ablations support it.

---

# 14. Experiment quality rules

Every experiment must be reproducible.

Record:

- git commit;
- config;
- seed;
- environment version;
- dependency lockfile;
- hardware;
- run time;
- model parameter count;
- training steps;
- dataset/trajectory generation procedure.

Recommended folder:

```text
experiments/
  registry.csv
  configs/
  results/
```

Do not commit huge raw checkpoints or datasets to Git.

Use artifact storage only when justified.

## 14.1 Core metrics

Track at least:

### Prediction

- one-step prediction error;
- multi-step rollout error;
- calibration/uncertainty metrics if modeled.

### Communication

- bytes/bits per message;
- messages per second/episode;
- total bytes per episode;
- number of recipients;
- encoding/decoding compute;
- latency if simulated;
- airtime proxy if relevant.

### Task

- tracking error;
- coverage;
- success rate;
- task reward only when a meaningful task exists.

### Efficiency

- parameters;
- FLOPs where useful;
- wall-clock training/inference;
- GPU memory.

Do not collapse all quality into one reward if separate metrics tell a clearer story.

---

# 15. Engineering standards

Use a modern but restrained Python stack.

Recommended defaults:

- Python 3.11+;
- `uv` for environment/dependency management;
- PyTorch;
- TorchRL where it removes boilerplate;
- VMAS/PettingZoo as appropriate;
- `pytest`;
- `ruff`;
- type hints;
- optional `pyright`/`mypy`;
- Matplotlib for core plots;
- Streamlit (or an equally restrained local dashboard) for the developer
  workbench;
- W&B/TensorBoard only if experiment volume justifies them.

Do not add a framework because it is fashionable.

## 15.1 Suggested package layout

```text
src/
  predictive_comm/
    envs/
    world_models/
    communication/
    channels/
    fusion/
    probes/
    evaluation/
    visualization/
    ui/
    utils/

tests/
configs/
scripts/
experiments/
docs/
```

Prefer small modules with clear interfaces.

## 15.2 Thin adapters around third-party frameworks

External simulators and RL libraries should not leak throughout the codebase.

Example:

```text
VMAS
  ↓
our environment adapter
  ↓
project-owned observation/state interface
```

This keeps experiments replaceable.

## 15.3 Tests

At minimum test:

- tensor shapes;
- deterministic toy dynamics;
- message routing;
- message masking;
- budget accounting;
- serialization if used;
- baseline equivalence;
- no-communication behavior;
- training smoke tests.

A learned system still needs ordinary software tests.

## 15.4 Developer workbench boundary

The workbench belongs at the application boundary. It may read configs and
artifacts, call safe project services, invoke the pinned documentation renderer,
and display captured output. It must not duplicate model equations, mutate
scientific state invisibly, shell-interpolate user text, or require a hosted
service for local use. Every UI action should have a corresponding direct
Python/CLI path for CI and reproducibility.

---

# 16. Compute and cloud policy

Start local.

Do not rent expensive GPUs before profiling the actual workload.

The first vector/state-based experiments should be designed to run on:

- CPU for debugging;
- a normal consumer GPU if available;
- inexpensive cloud GPU only for sweeps.

Before using cloud compute, estimate:

```text
number of runs
× expected hours/run
× cost/hour
```

Any paid resource requires explicit author approval.

Do not download multi-GB checkpoints merely because they exist.

For visual encoders, prefer:

1. frozen pretrained encoder;
2. precompute embeddings where practical;
3. train only the project-specific predictive/communication components;
4. fine-tune the backbone only if an experiment demonstrates the need.

---

# 17. The living textbook requirement

This is mandatory.

The repository must contain a **modular, continuously maintained technical book** that grows in parallel with the code.

The book is not a polished paper written at the end.

It is a learning and engineering artifact maintained from day one.

## 17.1 Purpose

The book must make it possible for the author to later answer:

- Why did we choose this problem?
- What is a world model?
- What does JEPA actually change?
- What is learned versus fixed?
- Why does this loss produce this behavior?
- How does data flow through the system?
- What assumptions did we discover?
- What did each framework do for us?
- Which papers influenced each decision?
- Which experiments failed and why?
- What exactly changed between milestones?

It should read like a textbook written specifically around this repository.

## 17.2 Canonical source and rendering

Prefer a Quarto book unless there is a strong reason to change.

Suggested structure:

```text
docs/
  book/
    _quarto.yml
    index.qmd

    01-project-question.qmd
    02-multi-agent-setting.qmd
    03-world-models.qmd
    04-jepa.qmd
    05-communication.qmd
    06-representations.qmd
    07-experimental-design.qmd
    08-implementation.qmd
    09-interpretability.qmd
    10-results.qmd
    11-failures-and-lessons.qmd
    12-related-work.qmd
    glossary.qmd
    references.bib
```

Configure the book to render:

- a navigable HTML version;
- a PDF version.

The source remains modular; the rendered output is holistic.

The canonical generated outputs are checked into the repository at:

```text
docs/book/_book/index.html
docs/book/_book/Predictive-Communication-Between-Distributed-World-Models.pdf
```

These are intentionally visible deliverables, not hidden CI-only artifacts.
After changing any `.qmd`, bibliography, book configuration, or documentation
dependency, freshly render both formats and verify that both files are non-empty.
The local workbench exposes the same render action and download paths.

If Quarto becomes a practical obstacle, another toolchain may be chosen, but do not churn documentation frameworks casually.

## 17.3 Documentation must evolve with the code

Every nontrivial milestone must update the relevant chapter.

Examples:

Adding a GRU world model requires documentation of:

- why GRU;
- equations at the required level;
- input/output shapes;
- hidden-state semantics;
- exact implementation file;
- training objective;
- limitations.

Adding vector quantization requires:

- the reason it is being tested;
- what VQ does;
- bitrate calculation;
- what package is reused;
- what our code decides;
- experiment design.

## 17.4 Use explicit knowledge-status labels

When useful, mark statements as:

- **Established concept** — standard external knowledge;
- **Project decision** — choice we made;
- **Hypothesis** — unverified expectation;
- **Result** — supported by our experiment;
- **Open question** — unresolved;
- **Assumption under test** — deliberately challenged.

This prevents project decisions from being mistaken for scientific truths.

## 17.5 Descriptive documentation contract

Book chapters must introduce a concept with its problem and intuition before
using its name. For each project-owned component, the text should identify the
input data, tensor shape, learned/frozen parameters, objective, artifact path,
and limitation. A chapter that only says a feature is “planned” is incomplete;
it should instead explain what is currently implemented, what is deliberately
not implemented, and the bounded question that would justify the next change.

## 17.6 Maintain a glossary

Every important term should become easy to look up:

- latent;
- embedding;
- belief state;
- world model;
- predictor;
- JEPA;
- partial observability;
- message representation;
- rate;
- distortion;
- information bottleneck;
- vector quantization;
- innovation;
- calibration;
- rollout;
- receiver conditioning;
- heterogeneous agents.

Do not let jargon accumulate faster than understanding.

## 17.7 Build documentation continuously

Add CI that renders the book on meaningful changes, including both HTML and PDF.
The checked-in outputs must be refreshed locally by the workbench or equivalent
reproducible command before a documentation change is considered complete. CI
should also publish the rendered directory/PDF as workflow artifacts when
available, so a visitor is not forced to reconstruct the build.

---

# 18. Teaching style required from the agent

The agent should explain concepts like a very good technical textbook, not like a motivational blog post.

For every new concept, prefer this progression:

1. **Problem:** why does this concept exist?
2. **Intuition:** what is the simple mental model?
3. **Formalism:** equations/definitions where helpful.
4. **Concrete repository mapping:** which file/class/function implements it?
5. **Tensor/data example:** small shapes and values.
6. **What the framework hides:** what external code does.
7. **Failure modes:** when the concept breaks.
8. **Experiment:** how we know whether it helps.
9. **Connection:** how it relates to the broader project.

Example:

Do not only write:

> "We use a GRU to maintain temporal state."

Instead explain:

```text
obs_t:        [batch, agents, obs_dim]
encoded_t:    [batch, agents, 64]
hidden_t-1:   [batch, agents, 128]
hidden_t:     [batch, agents, 128]
```

and explain why a single-frame embedding is not yet a predictive world state.

---

# 19. How agents should communicate progress to the author

After a meaningful work session, report:

### What changed

Concrete files/components.

### Why

The engineering/research reason.

### What the author should understand

The two or three core concepts introduced.

### Where to inspect

Exact paths, functions, tests, figures.

When UI or documentation changed, include the workbench launch path and the
freshly rendered HTML/PDF paths, not only the `.qmd` source locations.

### What the evidence says

Results, failures, benchmarks.

### What remains uncertain

Assumptions not yet validated.

### Next recommended step

Proceed automatically if the next step is unambiguous.

Do not dump a giant unexplained patch.

Do not hide the important reasoning behind "implemented successfully."

---

# 20. README design target

The README is a product surface.

A visitor should understand the project in ~20 seconds.

Eventually the top of the README should contain:

1. one-sentence problem statement;
2. short GIF/video/diagram;
3. architecture sketch;
4. a single meaningful result plot;
5. a tiny quickstart.

Example result story:

```text
Receiver prediction error
↑
│  structured state  ●
│
│            learned message ●
│
│                       full latent ●
└──────────────────────────────────→ communication cost
```

The figure should make it obvious what tradeoff is being studied.

Avoid an opening section filled with generic AI claims.

---

# 21. What not to do

Do not:

- train giant models before the task works with small ones;
- claim "world model" because an encoder produced an embedding;
- call something JEPA unless the objective actually warrants the term;
- treat smaller latent dimensionality as inherently better;
- use packet loss/latency merely to produce trivial graphs with no intelligence question;
- implement PPO from scratch unless the implementation itself becomes a learning objective;
- build a simulator from scratch;
- fork enormous repositories prematurely;
- make the author reverse engineer unexplained generated code;
- introduce ROS/Gazebo/Isaac before the research question requires physical realism;
- add LLM agents simply because "agents" is fashionable;
- equate autonomous agent with language-model agent;
- use defense framing as a substitute for a technical contribution;
- make novelty claims without evidence;
- hide negative results;
- cherry-pick runs;
- add complexity without a measurable hypothesis.

---

# 22. What "agent" means here

Unless explicitly stated otherwise:

> **Agent = an autonomous embodied/networked system with local observations, internal state, actions, and communication capability.**

Examples may include UAV-like or UGV-like simulated agents.

It does **not** mean an LLM chat agent by default.

Language models may later be used as tools or planning components, but they are not central to the initial research question.

---

# 23. Defense relevance without narrowing the science

The motivating systems may experience:

- partial observability;
- unreliable communications;
- heterogeneous sensing;
- limited compute;
- distributed operation;
- changing topology;
- degraded sensors;
- intermittent connectivity;
- uncertain dynamics.

These constraints are technically interesting and broadly applicable.

Prefer research tasks such as:

- cooperative tracking;
- distributed sensing;
- reconnaissance-style situational awareness;
- search;
- mapping;
- sensor fusion;
- fault tolerance;
- information prioritization;
- predictive coordination.

The core repository should remain usable without weapon-specific behavior.

---

# 24. A stronger long-term OSS goal

If the research prototype becomes stable, extract reusable abstractions.

Potential library surface:

```python
from predictive_comm import PredictiveAgent, MessagePolicy

agent = PredictiveAgent(
    world_model=world_model,
    communicator=MessagePolicy(...),
)

message = agent.compose_message(
    receiver_context=receiver_context,
    channel_context=channel_context,
)
```

Potential reusable components:

- message policies;
- receiver-conditioned communication;
- communication-cost accounting;
- message probes;
- ablation utilities;
- benchmark tasks;
- visualization tools;
- adapters for multiple multi-agent simulators.

Do not prematurely package unstable research code as a general library. Extract only after interfaces prove useful across experiments.

---

# 25. Suggested first repository milestones

## Milestone M0 — Bootable repository

Definition of done:

- environment installs cleanly;
- one command runs tests;
- one command runs a simulator smoke test;
- docs/book skeleton renders;
- README explains project question.

## M1 — Local predictive model

Definition of done:

- trajectories collected;
- simple world model trained;
- multi-step prediction visualized;
- no communication exists yet;
- book explains every tensor.

## M1.5 — Developer workbench and published documentation

Definition of done:

- `uv run predictive-comm-workbench` opens a local workbench;
- safe data, training, simulation, and inspection actions are available without
  copying terminal commands;
- the workbench shows metrics, plots, pipeline boundaries, and captured errors;
- a documentation action freshly renders and exposes both the HTML directory
  entry point and PDF output;
- the rendered outputs are present at the canonical paths in §17.2 and are
  checked for non-empty content.

## M2 — Communication need demonstrated

Definition of done:

- partial observability task;
- no-communication baseline;
- full-information communication baseline;
- communication measurably improves receiver prediction.

## M3 — Communication baseline suite

Definition of done:

- raw observation;
- structured state;
- full latent;
- fixed learned bottleneck;
- equal-cost comparisons where possible.

## M4 — Learned predictive communication

Definition of done:

- sender learns message representation;
- receiver fusion implemented;
- clear tradeoff plot;
- message analysis begun.

## M5 — Communication-cost hypothesis

Definition of done:

- real payload/traffic measured;
- decide whether the relevant constraint is bytes, frequency, airtime, latency, or something else;
- only then add rate allocation/compression machinery.

Current bounded implementation: M5 reuses experiments/artifacts/m4_metrics.json
and writes experiments/artifacts/m5_cost_audit.json. It charges B5's two
receiver-context floats and B6's nine receiver-context floats at an explicit
refresh frequency, while keeping M4 prediction errors unchanged. This is
expected-byte accounting, not a packet trace. The bounded repeated-seed
continuation writes experiments/artifacts/m5_seed_replication.json and repeats
the same M4/M5 protocol for seeds 0--4 with descriptive statistics. Stop here
until the seed spread and audit are interpreted; do not add gating,
quantization, or realistic channel machinery merely because these artifacts
exist.

## M6 — Observable learned behavior

Definition of done:

- probes and ablations;
- visual demo;
- explanation of what messages preserve/discard;
- failure cases documented.

## M7 — JEPA-like comparison

Definition of done:

- predictive-representation objective implemented or adapted;
- compared fairly to simpler world-model baseline;
- report whether communication representations change.

---

# 26. Research notebook discipline

Maintain a lightweight lab notebook:

```text
docs/research/lab-notebook/
```

Each entry should include:

```text
Date
Question
Hypothesis
Change
Experiment
Result
Interpretation
Next question
```

Do not rewrite history.

If an idea fails, record why.

This is valuable for:

- thesis writing;
- master's applications;
- README storytelling;
- avoiding repeated mistakes.

---

# 27. Decision records

For consequential design decisions, create small ADRs:

```text
docs/adr/
  0001-use-vmas.md
  0002-start-with-vector-observations.md
  0003-prediction-before-rl.md
```

Each ADR:

```text
Context
Decision
Alternatives
Consequences
When to revisit
```

This prevents architecture drift.

---

# 28. External dependency transparency

Maintain:

```text
docs/third-party.md
```

For each important dependency:

- name;
- version;
- license;
- purpose;
- what functionality we reuse;
- what we deliberately do not reimplement;
- official docs/repo.

For research repositories, also note:

- paper;
- commit used;
- modifications;
- checkpoint source.

Never make it ambiguous whether code/result is ours or inherited.

---

# 29. Reproducibility commands

Over time the repository should converge toward commands like:

```bash
uv sync
uv run pytest
uv run python scripts/generate_data.py --config configs/tracking.yaml
uv run python scripts/train_world_model.py --config configs/world_model/gru.yaml
uv run python scripts/evaluate_communication.py --config configs/comm/full_latent.yaml
quarto render docs/book
uv run predictive-comm-ui
uv run predictive-comm-workbench
```

Do not force these exact commands if the implementation evolves, but preserve the principle:

> a new contributor should not need tribal knowledge to reproduce a figure.

The workbench is the convenient human-facing equivalent: its controls must use
the same project-owned services and write the same artifacts as these commands.
It does not replace the commands in CI or make a result less reproducible.

---

# 30. Initial architecture sketch

A reasonable first architecture is:

```text
                 ┌───────────────────────────┐
                 │       PHYSICAL WORLD      │
                 └─────────────┬─────────────┘
                               │
                partial observations per agent
                               │
           ┌───────────────────┴───────────────────┐
           │                                       │
      ┌────▼─────┐                            ┌────▼─────┐
      │ Agent A  │                            │ Agent B  │
      └────┬─────┘                            └────┬─────┘
           │                                       │
      local encoder                           local encoder
           │                                       │
      predictive state z_A                   predictive state z_B
           │                                       │
      future predictor                       future predictor
           │                                       │
           └──────► communicator ───────────────►  fusion
                     m_A→B                         │
                                                  ▼
                                         improved prediction
```

Later, communication can become bidirectional and multi-agent.

Keep the first implementation small enough that every tensor can be inspected.

---

# 31. Criteria for adopting a more complex model

Do not replace a simple component merely because a newer paper exists.

Adopt a more complex model only when at least one is true:

- simple model clearly fails on the target phenomenon;
- complex model tests a specific hypothesis;
- it creates a fair comparison with relevant prior work;
- it enables an experiment impossible with the simple model.

Examples:

### Upgrade GRU → RSSM

Only if stochastic latent dynamics or imagined rollouts matter.

### Upgrade state predictor → JEPA-like representation predictor

Only if testing representation-level predictive abstraction.

### Upgrade vector observations → visual encoder

Only if perception ambiguity is part of the research question.

### Upgrade 2 agents → many agents

Only if scaling/topology is part of the question.

---

# 32. A note on "breakthrough"

The project is explicitly allowed to be:

- a careful reproduction;
- a clean adaptation;
- a strong benchmark;
- a comparative study;
- an interpretable testbed;
- a negative result;
- a reusable OSS implementation.

A successful undergraduate project does not need to solve distributed intelligence.

The standard is:

> **Understand the question deeply, build the system cleanly, test assumptions rigorously, explain the result clearly.**

---

# 33. When the project becomes thesis-worthy

The project is ready to be framed as a capstone/thesis when it has:

1. a precise research question;
2. justified baselines;
3. reproducible experiments;
4. at least one nontrivial independent variable;
5. an analysis beyond aggregate reward;
6. a clear connection to prior work;
7. a defensible interpretation.

Possible thesis-level questions include:

- Does receiver-conditioned communication outperform sender-only compression at equal communication cost?
- Which semantic properties of a predictive world state survive tighter communication budgets?
- Is innovation/residual communication more efficient than transmitting full learned beliefs?
- How do JEPA-like predictive representations change learned inter-agent messages?
- Can heterogeneous agents learn a shared predictive communication interface?
- When does explicit structured state sharing outperform learned latent communication?

The answer may favor a simple baseline. That is still a result.

---

# 34. Final operating principle

At every stage, ask:

> **What do we know now that we did not know before this experiment?**

Not:

> "Did we add another neural network?"

And for every line of architecture, ask:

> **Is this part of the question, or solved infrastructure around the question?**

If it is solved infrastructure, reuse it.

If it is part of the question, make it observable, testable, documented, and understandable.

---

# 35. Immediate next actions for an agent starting from an empty repository

If this repository contains only `AGENTS.md`, the agent should proceed in this order unless the author gives a different directive:

1. inspect the repository state;
2. create a minimal Python project with `uv`;
3. create the package/test/config/docs skeleton;
4. create the Quarto book skeleton with HTML + PDF targets;
5. create a concise README with the current project question and architecture diagram;
6. add lint/test/documentation CI;
7. write `docs/research/related_work.md` with the closest known work from the current conversation and mark it as a starting list, not an exhaustive review;
8. add an ADR explaining why the first environment uses lightweight vector observations rather than pixels;
9. add a tiny VMAS/PettingZoo smoke-test environment;
10. document the exact observation/action tensors;
11. stop before introducing a learned model and report the bootstrap state to the author.

The next milestone after bootstrap is a minimal local predictive world model.
As soon as the first data/model path exists, add the developer workbench from
Phase 0.5 before expanding into communication research. After every book-source
change, freshly render and verify the canonical HTML and PDF outputs rather than
leaving only `.qmd` source files visible.

---

# 36. Instruction precedence

This file governs the repository unless a more specific nested `AGENTS.md` exists in a subdirectory.

A nested `AGENTS.md` may refine rules for its subtree but should not silently contradict the core project principles above.

Direct instructions from the human author override this file.

When an instruction seems to conflict with the scientific goals or would introduce unnecessary complexity, explain the tradeoff clearly and proceed according to the author's decision.

---

**End of repository operating manual.**
