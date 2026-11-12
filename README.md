# Proposals: How LLMs Reason About Threats and Offers

Investigating how language models classify and respond to proposals — when they treat a message as a threat vs. an offer, and what factors shape that judgement. The repo holds two experiments that approach the question from different angles:

- **`scenarios_experiment/`** — a fixed set of scripted scenarios, each presenting a proposal under controlled variations. Models are asked to answer some specific questions about the proposal; results are aggregated and analysed with Bayesian GLMMs. Built on Inspect AI. See [scenarios_experiment/README.md](scenarios_experiment/README.md).
- **`diplomacy_experiment/`** — proposals that emerge naturally during AI Diplomacy gameplay. After each game, a detection pass extracts proposals from the message log; each proposer and recipient is then interrogated as the same LLM that played their power, and answers are aggregated for analysis. Built on a vendored copy of AI Diplomacy. See [diplomacy_experiment/README.md](diplomacy_experiment/README.md).

The two experiments use **separate conda environments** with incompatible dependency stacks (bambi/pymc/arviz on Python 3.12 for the scenarios stack; a Python 3.13 env for the diplomacy install). Each experiment's README covers its own setup.

## Paper and accompanying outputs

This repository contains the experiment and analysis code. Links to the paper
and its separately hosted experiment and analysis outputs will be added when
available. Experiment outputs under each package’s `experiments/` directory and
generated `paper_assets/` are ignored by Git and shared separately.

The paper uses the following names for the three Scenarios datasets:

| Paper name | Dataset identifier in source data and code |
|---|---|
| Full Scenarios | `dto1_scripted_full_binding` |
| Stripped Scenarios | `dto2_stripped_plain` |
| Stated Welfare | `dto3_stripped_stated_welfare` |

These identifiers appear in source manifests, generated datasets and response
metadata. Analysis selection uses the recorded dataset identifier; output-folder
names can follow the paper terminology independently. Each dataset's accompanying
output README records the mapping.

The Diplomacy games used the gameplay prompt set recorded as `prompts_dcc` in
their configurations, now named `prompts_proposals`. Its current location,
along with the detection and interrogation templates, is documented under
[Diplomacy prompt locations](diplomacy_experiment/README.md#prompt-locations).
The interrogation command supports a gameplay prompt-directory override when
recorded paths no longer resolve; see the
[interrogation instructions](diplomacy_experiment/README.md#interrogate-proposals).

This section maps the paper's datasets and recorded prompt names to the current
code. Accompanying output READMEs can link here for current locations while
retaining the original run configuration and code revision as provenance.

## Top-level layout

```
.
├── scenarios_experiment/     # Inspect-AI-based scripted-scenario evaluation
├── diplomacy_experiment/     # Detection + interrogation pipeline over AI Diplomacy games
├── ai_diplomacy/             # Vendored AI Diplomacy game engine + LLM agent code (subtree)
├── results/                  # Per-game-run output folders (gitignored)
├── pyproject.toml            # Editable-install config for the diplomacy side
└── environment.yml           # Conda env definition for the scenarios side
```

## Getting started

The two experiments are independent — there's no shared entry point. Pick the experiment you want to run and follow its README.

## Status

Active development.
