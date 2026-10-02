<div align="center">

# predictive communication

**What should an autonomous vehicle say when another vehicle cannot see?**

<a href="https://github.com/AlperKartkaya/picture/tree/main/demo"><img src="https://img.shields.io/badge/explore_the_story-17211f?style=for-the-badge" alt="Explore the autonomous vehicle story"></a>
<a href="./docs/book/_book/index.html"><img src="https://img.shields.io/badge/read_the_book-236a85?style=for-the-badge" alt="Read the book"></a>
<a href="./docs/recordly-demo-tutorial.md"><img src="https://img.shields.io/badge/make_a_trailer-a9552a?style=for-the-badge" alt="Make a trailer"></a>

<br>

[![CI](https://github.com/AlperKartkaya/picture/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AlperKartkaya/picture/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-236a85?labelColor=17211f)

</div>

Two autonomous vehicles move through the same neighborhood but see different
parts of it. Vehicle B can warn Vehicle A about a pedestrian hidden from A's
local view. The Three.js viewer now inspects real learned outputs from a held-out synthetic
vehicle-oriented experiment. The original cooperative-tracking experiment
remains reproducible and separate.

```text
  B sees hidden motion ── selected message ──▶ A updates its prediction
          ╲                                      ╱
           └──────────── same world ────────────┘
```

## Try it

```bash
uv sync
uv run predictive-comm-ui
```

The default Three.js scene loads `demo/data/vehicle-evidence.json`: recorded
observations, learned embeddings, object predictive states, selected messages,
and forecasts from a held-out test episode. The six-chapter story lasts 18 seconds.
Automatic A/B close-ups show their local fogged views; the post-message return to
A also shows the mint shared pedestrian forecast through the occlusion.
Traffic is illustrative: the van starts farther back and moves to the stop line;
A slows after delivery and stops before the line/crosswalk. Source model outputs,
scores and signal changes remain unchanged; the moving scene is not a new driving
experiment. The final three seconds are an explicitly labeled crossing ending.
Click a car to pause and inspect its view; click again or press Escape to resume
at the same moment. Scrubbing, fullscreen and a same-world zero-message
intervention remain available.
**Recorded model** toggles to the original illustrative story.

## Run the actual study

```bash
uv run python scripts/evaluate_vehicle_communication.py \
  --config configs/communication/vehicle_predictive.yaml
uv run python scripts/export_vehicle_replay.py \
  --run-dir experiments/artifacts/vehicle_predictive \
  --output demo/data/vehicle-evidence.json
```

Two independently observed histories share model parameters, not observations:
`observation16 → embedding24 → GRU48 → three object states16 → future positions`.
B's receiver-conditioned network selects one object and encodes eight values;
A's trained fusion changes its predictive state before the frozen forecast head.
Fusion is per tick, not feedback into the next GRU update. The viewer compares
**the same B6 weights with zeroed payload/selector** against the normal message;
the separately trained no-communication B0 is a distinct experimental baseline.

The three-seed study includes B0–B6, episode-level train/validation/test splits,
zero/shuffled messages and shuffled context, serialized packet costs, and
artifact/source hashes. [Recorded results](experiments/vehicle_predictive/results.json)
are preliminary and include a negative result: complementary-subset forecast
ADE is **1.391 m for B6**, **1.361 m for B4**, and **0.723 m for B5 innovation**.
B6's selector collapsed to a fixed object slot in each run; dynamic adaptive
selection is not established.

This is learned predictive communication on **scripted MPE2 particle motion**,
with known object identities, exact visible positions, geometric occlusion and
ideal synchronous transport. It is not trained driving, camera/LiDAR perception,
measured radio behavior, safety, or external-data generalization evidence.
The concept mode uses fixed browser-side rules; `demo/replay.html` preserves
the historical tracking replay.

## Keep going

- [Autonomous-vehicle story](./demo/index.html)
- [Recorded experiment replay](./demo/replay.html)
- [Recorded replay GIF preview](./docs/media/replay.gif)
- [Observation → embedding → prediction](./docs/book/04-embedding-pipeline.qmd)
- [Record a polished project trailer](./docs/recordly-demo-tutorial.md)
- [Developer workbench](./docs/developer-workbench.md)
- [Research paper HTML](./docs/paper/_output/paper.html) · [PDF](./docs/paper/_output/paper.pdf) · [editable draft](./docs/paper/paper.qmd)
- [Living technical book](./docs/book/_book/index.html)
- [Architecture decisions](./docs/adr/)

<p align="center"><sub>Small models. Visible evidence. Honest failure cases.</sub></p>
