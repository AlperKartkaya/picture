# Third-party dependencies

This list is intentionally short while the project is bootstrapped. Versions are pinned by `uv.lock`; update this document when an important dependency or checkpoint is added.

| Dependency | Locked version | License | Purpose | We reuse | We own | Official source |
| --- | --- | --- | --- | --- | --- | --- |
| [PettingZoo](https://pettingzoo.farama.org/) | 1.27.0 | MIT | Standard multi-agent environment API and validation helpers | `ParallelEnv` interface and `parallel_api_test` contract | Our adapter boundary and experiment semantics | Farama Foundation |
| [MPE2](https://mpe2.farama.org/) | 1.1.0 | MIT | Maintained MPE-style multi-agent reference environments | Reference dynamics, spaces, and episode lifecycle | The adapter and future instrumentation | Farama Foundation |
| [Gymnasium](https://gymnasium.farama.org/) | 1.3.0 | MIT | Typed action/observation spaces | `Box` validation and sampling | How spaces map to this task | Farama Foundation |
| [NumPy](https://numpy.org/) | 2.4.6 | BSD-3-Clause | Array math and seeded state for the contract fixture | Array operations and random generator | Fixture dynamics and state transitions | NumPy project |
| [PyTorch](https://pytorch.org/) | 2.13.0 | BSD-3-Clause | Tensor operations, automatic differentiation, GRU, Adam | `nn.Linear`, `nn.GRU`, autograd, optimizer | Model architecture, target, training split, and rollout protocol | PyTorch project |
| [Matplotlib](https://matplotlib.org/) | 3.11.1 | PSF | Static rollout figures | Figure primitives and rasterization | Which quantities are plotted and how they are interpreted | Matplotlib project |
| [PyYAML](https://pyyaml.org/) | 6.0.3 | MIT | Small experiment/configuration files | YAML parsing | Configuration schema and defaults | PyYAML project |
| [Streamlit](https://streamlit.io/) | 1.62.0 | Apache-2.0 | Local developer workbench | Browser UI server, widgets, charts, and interaction lifecycle | Workbench layout, safe actions, service boundary, evidence labels, and artifact semantics | Streamlit project |
| [uv](https://docs.astral.sh/uv/) | 0.10.11 | MIT/Apache-2.0 | Reproducible environments and lockfile | Resolution, sync, and script execution | Project code and experiment semantics | Astral |
| [Ruff](https://docs.astral.sh/ruff/) | 0.16.5 | MIT | Formatting and linting | Static checks and formatter | Code quality policy | Astral |
| [Pytest](https://docs.pytest.org/) | 8.4.2 | MIT | Test runner | Test discovery/assertion machinery | Behavioral tests and acceptance criteria | Pytest project |
| [pytest-cov](https://pytest-cov.readthedocs.io/) | 6.3.0 | MIT | Coverage reporting | Coverage plugin | Coverage thresholds/report interpretation | pytest-cov project |
| [Quarto](https://quarto.org/) | 1.10.18 | MIT | Living-book rendering | Pandoc/HTML/PDF orchestration | Book source and publishing configuration | Quarto project |
| [Tectonic](https://tectonic-typesetting.github.io/) | 0.17.0 | MIT | Local LaTeX engine for the PDF target | TeX compilation and package resolution | PDF source and layout decisions | Tectonic project |

M1 generates a small project-owned checkpoint locally; no pretrained checkpoint,
large dataset, or external research repository is used.

## Research-code and dataset review boundary

The vehicle-oriented study reuses MPE2 under its MIT license for particle
dynamics and episode lifecycle. MPE2 is not an autonomous-driving simulator;
the project owns the scenario semantics, observation contract, predictive
model, message construction, and evaluation.

The following projects inform related-work review but are not dependencies:

| Project | Status in this repository | License / permission note |
| --- | --- | --- |
| [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) | No code, model, or dataset copied | Repository terms are more restrictive than this project's reuse boundary; review again before any future adoption |
| [Where2comm](https://github.com/MediaBrain-SJTU/Where2comm) | No source copied | Reuse permission is unresolved; citation of the published paper does not grant permission to copy its implementation |
| [OPV2V](https://mobility-lab.seas.ucla.edu/opv2v/) | Candidate future external evaluation only | No dataset is currently downloaded or evaluated; complete a license and data-governance review before use |

Published descriptions may be cited and independently reimplemented, but code
reuse requires a separate license check. The current vehicle particle fixture
does not depend on any of these repositories.
