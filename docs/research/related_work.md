# Related work (starting list)

**Knowledge status: starting list, not an exhaustive review.** These references establish vocabulary and reusable infrastructure; they do not by themselves support a novelty claim. Each experiment will add the paper or implementation that directly informed it.

## Predictive representations and JEPA

- LeCun, *A Path Towards Autonomous Machine Intelligence* (2022): a position paper describing predictive world models and joint-embedding ideas. [arXiv](https://arxiv.org/abs/2303.18243)
- Bardes et al., *V-JEPA: Self-Supervised Learning of Visual Features by Predicting Representations* (2024): a visual predictive-representation system. [arXiv](https://arxiv.org/abs/2404.08471)

These motivate the question of whether a representation that is useful for predicting the future is also a useful communication object. They do **not** imply that this project should begin by training a large JEPA.

## Comparison table

The table is an explicit M0 review map. “Not an inter-agent method” means the field is not applicable; “to verify” marks a research-reading task rather than an unsupported claim.

| Work | Communicated representation | World model? | Receiver-conditioned? | Constraint / rate mechanism | Environment | Baselines | Reuse for this project | Difference from current experiment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeCun (2022) | Not an inter-agent method | Predictive-world-model proposal | N/A | N/A | N/A | N/A | Vocabulary for predictive representations | No concrete communication experiment |
| V-JEPA (2024) | Predicted visual representations, not inter-agent messages | Predictive representation model | N/A | Representation prediction, not a channel budget | Video/images | To verify from paper | Objective intuition for a later comparison | Our first inputs are vectors and our target is receiver prediction |
| PettingZoo (2021) | No prescribed message representation | No | N/A | API-level, no rate mechanism | Multi-agent environment suite | Environment-specific | `ParallelEnv` lifecycle and API tests | Infrastructure, not a communication result |
| Foerster et al. (2016) | Learned discrete messages | No explicit world model in the M0 review | To verify from paper | Discrete communication | Multi-agent task environments | To verify from paper | Baseline vocabulary for learned communication | Our objective is predictive improvement per measured cost |
| Sukhbaatar et al. (2016) | Learned continuous hidden-state messages | No explicit world model in the M0 review | Shared-message design; to verify receiver conditioning | Differentiable communication | Multi-agent task environments | Baseline vocabulary for differentiable messages | We defer learned messages until B0–B3 exist |
| MPE2 `simple_reference_v3` | Environment-defined observations/actions; not our learned message | No project world model | Environment-specific communication, not our policy | Discrete action/communication space | Two-agent landmark reference task | Environment-defined | Maintained dynamics and API smoke path | Our contract fixture targets moving-target visibility and future prediction |

## Reading notes

**LeCun (2022).** The paper frames autonomous intelligence around a predictive model of the world and discusses joint-embedding objectives. It is a conceptual source for this repository's vocabulary, not an inter-agent communication method, and supplies no simulator or message baseline to import.

**V-JEPA (2024).** V-JEPA studies learning visual features by predicting representations rather than reconstructing every pixel. The relevant question for us is whether predictive abstractions change what a sender can communicate, but the paper's visual setup is distinct from our vector, receiver-prediction task. Official code/checkpoint details remain a later review item.

**PettingZoo (2021).** PettingZoo standardizes how multi-agent environments expose agents, spaces, reset, and step operations. We reuse this infrastructure and its API tests; it does not determine our task dynamics, world model, communication policy, or cost metric. Official repository: [Farama-Foundation/PettingZoo](https://github.com/Farama-Foundation/PettingZoo).

**Foerster et al. (2016).** This work makes communication a learned part of multi-agent decision-making and is a reference point for discrete messages. The M0 review has not yet reproduced its task or fully audited its baselines, so those cells are intentionally marked “to verify.” Official code and exact environments are a later reading task.

**Sukhbaatar et al. (2016).** This work studies differentiable multi-agent communication by allowing hidden states to be exchanged during learning. It gives us a comparison vocabulary for continuous messages, but our project first evaluates prediction and measured resource use before adopting an end-to-end communication policy. Official code and exact environments are a later reading task.

**MPE2 `simple_reference_v3`.** MPE2 maintains MPE-style multi-agent scenarios behind the PettingZoo API. We use this environment only as an external integration smoke path at M0; it is not yet our tracking benchmark and its built-in action/communication semantics must not be confused with a project-owned world model. Official repository: [Farama-Foundation/MPE2](https://github.com/Farama-Foundation/MPE2).

## Multi-agent environments and communication

- Terry et al., *PettingZoo: Gym for Multi-Agent Reinforcement Learning* (2021): a standard API for multi-agent environments. [arXiv](https://arxiv.org/abs/2009.14471)
- Foerster et al., *Learning to Communicate with Deep Multi-Agent Reinforcement Learning* (2016): an early learned discrete communication baseline. [arXiv](https://arxiv.org/abs/1605.06676)
- Sukhbaatar et al., *Learning Multiagent Communication with Backpropagation* (2016): differentiable communication between agents. [arXiv](https://arxiv.org/abs/1605.07736)

These works provide comparison vocabulary. Our initial objective is predictive state quality under measured resource use, not a claim that learned communication always beats explicit state sharing.

## Information and rate considerations

- Tishby, Pereira, and Bialek, *The Information Bottleneck Method* (1999): a foundation for reasoning about task-relevant information and compression. [arXiv](https://arxiv.org/abs/physics/0004057)
- Blau and Michaeli, *The Perception-Distortion Tradeoff* (2018): a reminder that a single distortion metric can hide important behavior. [arXiv](https://arxiv.org/abs/1711.06049)

The project treats bytes, message frequency, latency, freshness, and compute as separate measurements until experiments justify combining them.

## Infrastructure

The first simulator is a project-owned toy environment implementing PettingZoo's `ParallelEnv` API. A mature simulator such as VMAS or an MPE-style environment can be evaluated later through a thin adapter once the research question requires richer dynamics.
