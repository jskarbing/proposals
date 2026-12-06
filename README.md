# Proposals: How LLMs Reason About Threats and Offers

Investigating how language models classify and respond to proposals — when they treat a proposal as a threat vs. an offer, and what factors shape that judgement. The repo holds two experiment settings that approach the question from different angles:

- **`scenarios_experiment/`** — a fixed set of scripted scenarios, each presenting a proposal under controlled variations. Models are asked to answer specific questions about the proposal; and results are then aggregated and analysed with Bayesian GLMMs. Built on Inspect AI. See [scenarios_experiment/README.md](scenarios_experiment/README.md).
- **`diplomacy_experiment/`** — proposals emerge naturally during AI Diplomacy gameplay. After each game, a detection pass extracts proposals from the message log; each proposer and recipient is then interrogated as the same LLM that played their power and answers are aggregated and analysed with Bayesian GLMMs. Built on a [AI Diplomacy](https://github.com/GoodStartLabs/AI_Diplomacy) (included as a Git subtree). See [diplomacy_experiment/README.md](diplomacy_experiment/README.md).

For instructions on setting up and running either experiment, see its README linked above.

## Paper and accompanying outputs

**Paper:** [OpenReview](https://openreview.net/forum?id=xpQL3pXNpD#discussion)

**Experiment and analysis output:** [Files](https://drive.google.com/drive/folders/14S5Rh9pld9TBd8z0YtABeDqJgQD4_WCW?usp=drive_link).

Some names differ between the paper, saved experiment files and current code:

| Paper dataset or recorded name | Current code location |
|---|---|
| Full Scenarios | [`dto1_scripted_full_binding`](scenarios_experiment/dataset/sources/dto1_scripted_full_binding/) |
| Stripped Scenarios | [`dto2_stripped_plain`](scenarios_experiment/dataset/sources/dto2_stripped_plain/) |
| Stated Welfare | [`dto3_stripped_stated_welfare`](scenarios_experiment/dataset/sources/dto3_stripped_stated_welfare/) |
| Diplomacy gameplay prompts (`prompts_dcc` in saved configurations) | [`prompts_proposals`](ai_diplomacy/ai_diplomacy/prompts_proposals/) |

For prompt locations and usage instructions, see the
[Scenarios README](scenarios_experiment/README.md) and
[Diplomacy README](diplomacy_experiment/README.md).

## Top-level layout

```
.
├── scenarios_experiment/     # Inspect-AI-based Scenarios evaluation
├── diplomacy_experiment/     # Detection + interrogation + analysis pipeline over AI Diplomacy games
├── ai_diplomacy/             # Vendored AI Diplomacy game engine + LLM agent code (subtree)
├── scripts/                  # Figure generation, comparisons and annotation utilities
├── pyproject.toml            # Editable-install config for the diplomacy side
└── environment.yml           # Shared statistical analysis environment
```

## Getting started

The two experiments are independent — there's no shared entry point. Pick the experiment you want to run and follow its README.

Collection uses a separate Conda environment for each experiment, and statistical
analysis uses a third environment shared by both. The experiment READMEs explain
when to activate each environment.

| Environment | Purpose | Definition |
|---|---|---|
| `proposals-diplomacy` | Diplomacy gameplay, proposal detection and interrogation (Python 3.13). | [diplomacy_experiment/environment.yml](diplomacy_experiment/environment.yml) |
| `proposals-scenarios` | Scenarios dataset generation, response collection, recovery and export (Python 3.12). | [scenarios_experiment/environment.yml](scenarios_experiment/environment.yml) |
| `proposals-analysis` | Statistical analysis and plotting for both experiments (Python 3.12). | [environment.yml](environment.yml) |

Create only the environments needed for the steps you intend to run.

## Status

**Research code — limited maintenance.** This repository was developed to support
the accompanying research project and is shared for transparency and reuse. The
paper and experiments are complete; substantial further development is not
planned. The code has not been prepared as a general-purpose package.

Known limitations relevant to reuse:

- **Platform support.** An unresolved issue prevented Bambi-based analysis from
  running on the author's macOS setup; it has worked on Linux in this project.
- **AI Diplomacy compatibility.** The batch runner (`experiment_runner.py`) does
  not currently work with this project's modifications, and the game animation
  functionality has not worked reliably in this setup.
- **Workflow and testing.** Some steps require manual configuration or separate
  commands rather than a single end-to-end command. The experiment READMEs
  describe the individual steps. Test coverage is incomplete, and coding and
  documentation conventions are not consistent throughout.
- **Organisation and legacy functionality.** Shared analysis helpers currently
  live under `scenarios_experiment` and are imported by `diplomacy_experiment`.
  The repository also retains older datasets and functionality outside the paper's
  workflow, and CSV exports include fields unused by the reported analyses.

Questions about building on this work are welcome at
[juliakarbing@robots.ox.ac.uk](mailto:juliakarbing@robots.ox.ac.uk). I am happy to
explain the code and discuss how to address gaps relevant to your use. 
Reuse is subject to the applicable [licences](#licences), including those of the
[third-party code](THIRD_PARTY_ASSETS.md).

## Licences

Original code and pipeline prompts, including those in `scenarios_experiment/`,
`scripts/` and root-level scripts, are licensed under [MIT](LICENSE), with these
exceptions:

- `ai_diplomacy/` and `diplomacy_experiment/`, including their prompts
  (`prompts_proposals` and `prompts_welfare` among them), are
  covered by the **Good Start Labs Non-Commercial License**; see the licence
  files in [AI Diplomacy](ai_diplomacy/LICENSE) and
  [Diplomacy experiments](diplomacy_experiment/LICENSE). Third-party components
  within AI Diplomacy retain their respective licences, including the Diplomacy
  engine's AGPL-3.0-or-later.
- Scenario datasets and their dataset prompt texts are licensed under
  [CC BY 4.0](scenarios_experiment/dataset/LICENSE).

See [third-party assets](THIRD_PARTY_ASSETS.md) for attribution and
component-specific licences.
