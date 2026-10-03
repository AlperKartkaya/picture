# Related work

**Knowledge status:** focused starting map, not an exhaustive systematic review. These sources define nearby methods and reusable infrastructure. They do not support a novelty claim for this project.

## Predictive representations

- LeCun, *A Path Towards Autonomous Machine Intelligence* (2022): a position paper on predictive world models and joint-embedding ideas. [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf)
- Bardes et al., *Revisiting Feature Prediction for Learning Visual Representations from Video* (2024): the V-JEPA visual predictive-representation study. [arXiv](https://arxiv.org/abs/2404.08471)

These works motivate learning representations that retain future-relevant information. They do not imply that an observation encoder is automatically a world model, that the current GRU is a JEPA, or that a visual backbone is needed for the first communication experiment.

## Cooperative vehicle communication

- Wang et al., *V2VNet: Vehicle-to-Vehicle Communication for Joint Perception and Prediction* (2020): intermediate feature exchange for joint perception and motion forecasting. [ECCV paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470596.pdf)
- Hu et al., *Where2comm: Communication-Efficient Collaborative Perception via Spatial Confidence Maps* (2022): spatial-confidence-driven selection of where to communicate. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1f5c5cd01b864d53cc5fa0a3472e152e-Abstract-Conference.html)
- Liu et al., *Who2com: Collaborative Perception via Learnable Handshake Communication* (2020): learnable partner selection for collaborative perception. [arXiv](https://arxiv.org/abs/2003.09575)
- Liu et al., *When2com: Multi-Agent Perception via Communication Graph Grouping* (2020): communication graph grouping for multi-agent perception. [CVPR](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_When2com_Multi-Agent_Perception_via_Communication_Graph_Grouping_CVPR_2020_paper.html)
- Xu et al., *V2X-ViT: Vehicle-to-Everything Cooperative Perception with Vision Transformer* (2022): transformer-based cooperative perception with practical V2X perturbations in scope. [arXiv](https://arxiv.org/abs/2203.10638)
- Xu et al., *OPV2V: An Open Benchmark Dataset and Fusion Pipeline for Perception with Vehicle-to-Vehicle Communication* (2022): simulated cooperative-perception data and a fusion pipeline. [arXiv](https://arxiv.org/abs/2109.07644)

V2VNet is particularly close in motivation because it includes both perception and motion forecasting. The difference is experimental scale and target: this repository first isolates future-position prediction from small recurrent local states and asks whether receiver-conditioned communication survives causal, cost, and shuffle controls. That narrower fixture is not a substitute for the sensor-scale evaluations above.

## Comparison map

| Work | Communicated representation | Predictive state / target | Receiver-aware selection | Communication constraint | Environment | Reuse here | Current difference |
|---|---|---|---|---|---|---|---|
| V2VNet (2020) | Learned intermediate spatial features | Joint perception and motion forecasting | Aggregation across vehicle messages | Message feature exchange | Driving scenes | Problem framing and evaluation vocabulary | We use vector observations and a frozen future-position head |
| Where2comm (2022) | Spatially selected feature maps | Collaborative perception | Spatial confidence maps | Communication volume selection | Cooperative driving datasets | Selection and cost comparison concepts | We select one known object slot and test prediction interventions |
| Who2com (2020) | Features from selected collaborators | Collaborative perception | Learnable handshake/partner selection | Selective connectivity | Multi-agent perception | Partner-selection vocabulary | Our first fixture fixes one sender and one receiver |
| When2com (2020) | Features over a learned communication graph | Multi-agent perception | Learned graph grouping | Selective communication graph | Multi-agent perception | Communication-trigger vocabulary | We hold topology fixed and isolate message contents |
| V2X-ViT (2022) | Fused V2X features | 3-D perception | Cross-agent attention | Pose/delay-aware fusion setting | Cooperative driving datasets | Later robustness questions | We do not yet model raw sensors, pose error, or delay |
| OPV2V (2022) | Sensor/intermediate features in fusion baselines | 3-D object perception | Method-dependent | Dataset and benchmark protocols | CARLA-derived cooperative driving | Candidate external evaluation | No OPV2V data or code is used in the current particle study |
| LeCun (2022) | Not an inter-agent method | General predictive-world-model proposal | N/A | N/A | Conceptual | World-model vocabulary | No concrete communication experiment |
| V-JEPA (2024) | Not an inter-agent message | Predicted video representations | N/A | Representation prediction, not channel cost | Video | Later objective comparison | Current model predicts structured future positions |
| MPE2 1.1.0 | No prescribed project message | Environment state transitions | N/A | Environment API only | Particle worlds | MIT-licensed dynamics and lifecycle | Not a driving simulator or scientific communication result |

## Experimental position

The implemented controlled study has two scripted particle observers, three identity-known pedestrian slots, a local GRU world model, and a common frozen multi-horizon forecast head. It compares no communication, raw local observations, causal timestamped tracks, full object predictive states, a learned fixed bottleneck, a selected causal innovation, and a receiver-conditioned selected-object message.

This design deliberately avoids three unsupported leaps:

1. **Learned is not assumed better.** Causal structured messages remain first-class baselines.
2. **Small is not assumed cheap.** Headers, forward payload, and receiver context are counted separately.
3. **A better decoder score is not assumed to prove useful content.** Zero-message, shuffled-message, and shuffled-context interventions are required.

## Infrastructure and source-use boundary

MPE2 provides maintained particle-world infrastructure under the MIT license. The new neighborhood adapter uses MPE2 particle integration while the repository owns the scripted vehicle-oriented scenario, visibility geometry, observation contract, recurrent world model, communication baselines, cost accounting, and evaluation protocol. The earlier project-owned cooperative-tracking fixture remains in the repository as historical controlled evidence; it is not silently relabeled as the vehicle study.

OpenCOOD is relevant prior infrastructure for cooperative perception, but its repository terms are more restrictive than this project's intended open-source reuse boundary; no OpenCOOD code is copied. Where2comm is relevant prior work, but reuse permission for its research repository has not been resolved; no Where2comm source is copied. Papers may still be cited and methods may be independently reimplemented from published descriptions subject to a fresh license review.

## Claims this map does not support

The sources above do not establish that this project is first, novel, state of the art, safe for driving, robust to real networks, or superior to sensor-scale cooperative-perception systems. Those claims are outside the present evidence.

## Focused next-experiment check (2026-10-03)

This is a bounded primary-source check, not an exhaustive updated survey.
[The research contract](../book/01-project-question.qmd) ranks the proposed
experiments and distinguishes them from implemented/recorded behavior.

- Lowe et al., *On the Pitfalls of Measuring Emergent Communication* (AAMAS 2019):
  [primary paper](https://arxiv.org/abs/1903.05168). Studies how apparent message
  statistics can mislead when assessing communication; interventions assess
  effects rather than correlation alone. This supports our zero/shuffle tests,
  not a claim that our selector's failure has been explained. No upstream code
  is adopted; neither a world-model architecture nor a radio budget is its
  contribution to this fixture.
- [Where2comm §4.3](https://proceedings.neurips.cc/paper_files/paper/2022/file/1f5c5cd01b864d53cc5fa0a3472e152e-Paper-Conference.pdf)
  explicitly separates request maps and selected feature delivery. Its spatial
  collaborative-perception selection is not our object-token selector. **Our
  inference:** test aligned sender-context versus matched zero-context training,
  and subsequently recompute forecasts under causal context-refresh schedules.
- [V2VNet §3.2 and evaluation](https://arxiv.org/abs/2008.07519) handles observation
  timing and evaluates motion forecasting at multiple horizons. **Our inference:**
  stratify existing horizon errors by observation age and compare causal
  last-position/constant-velocity tracks before adding recurrent message memory.

No source establishes that these proposals improve our negative result. They
motivate falsifiable controls. The already-inspected held-out episodes may be
used for exploratory diagnosis, not relabeled as a fresh confirmatory study.
No model, dataset, dependency or source-code reuse is introduced by this check.
