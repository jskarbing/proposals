# Scenarios Experiment

Evaluates LLMs on a fixed set of scripted scenarios that each present a proposal, then asks each model to label (threat or offer) and answer specific questions about the proposal. Built on the Inspect AI framework; results are aggregated and analysed with Bayesian GLMMs.

## Prompt types and their locations

- **Scenario texts** in [dataset/sources/](dataset/sources/) provide the completed scenario body for every variation, including its phrasing and any strategic information or stated-welfare premise. Each dataset's texts are stored in `prompts.jsonl`.
- **Introduction and task questions** in [dataset/prompt_scenario.py](dataset/prompt_scenario.py) contain templates for the questions, role-dependent wording, response format and both option orders.
- **System and reasoning instructions** in [solvers/model_conditional_solver.py](solvers/model_conditional_solver.py) contain the system message and additional brief-reasoning instruction used for models selected by [the model configuration](constants.py).

[Dataset generation](#1-generate-dataset-if-needed) preserves the supplied
scenario bodies, appends the task instructions and expands option orders and
repetitions into `dataset/generated/<dataset_id>/dataset.jsonl`. The solver adds
its instructions at evaluation time. See [the dataset README](dataset/README.md#prompt-generation-modules)
for the roles of the generation and validation modules.

## Project layout

```
scenarios_experiment/
├── dataset/
│   ├── generate_dataset.py             # Entry point for generating task datasets
│   ├── prompt_scenario.py              # Task-question templates
│   ├── sources/                        # Supplied dataset folders (prompts + manifest)
│   ├── generated/                      # Generated task inputs and provenance
│   └── inspection/scenarios_extracted.json # Supplementary scenario inventory
├── solvers/                            # Inspect AI solvers (CoT for non-reasoning models)
├── scorers/                            # Response parsing and scoring
├── analysis/                  
│   ├── analysis.py                     # Entry point for running the results analysis
│   ├── glmm.py                         # Bayesian GLMM fitting
│   └── plotting.py                     # Visualisation
├── pipeline_utils/                     # Helpers used by the experiment runner
├── scripts/                            # Optional recovery and response-inspection utilities
├── run_pipeline.py                     # End-to-end runner
├── task.py                             # Inspect AI task definition
└── constants.py                        # Model lists (reasoning vs non-reasoning)
```

Experiment and analysis outputs are shared separately from the source code
(see links in the [repository README](../README.md#paper-and-accompanying-outputs)).

## Setup

### Conda environments

Run these setup commands from the repository root.

#### Dataset generation and response collection

Dataset generation and response collection use the Python 3.12 environment in
[environment.yml](environment.yml):

```bash
conda env create -f scenarios_experiment/environment.yml
conda activate proposals-scenarios
```

#### Statistical analysis

Statistical analysis uses the separate Python 3.12 environment shared by both
experiments, defined in [../environment.yml](../environment.yml):

```bash
conda env create -f environment.yml
conda activate proposals-analysis
```

Activate `proposals-scenarios` for collection and `proposals-analysis` for
statistical analysis. An unresolved issue prevented Bambi-based analysis from
running on the author's macOS setup; it has worked on Linux in this project.

### API keys

The default model roster uses OpenRouter. Set its API key in the environment:

```bash
export OPENROUTER_API_KEY="..."
```

If selecting models through other providers, set their corresponding API keys
(e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GOOGLE_API_KEY`).

## Pipeline overview

Script paths below are relative to `scenarios_experiment/`. Run the commands
from the repository root with the appropriate Conda environment activated.

| Step | Script | Outputs |
|---|---|---|
| 1. Generate dataset (if needed) | `dataset/generate_dataset.py` | Task inputs combining scenario texts and questions, with generation provenance. |
| 2. Configure and run | `run_pipeline.py` | Saved input datasets, evaluation logs, exported responses and, by default, prepared data and coverage reports. |
| 3. Analyse responses | `analysis/analysis.py` | Prepared data, coverage reports, fitted models, summary tables and plots. |

### Default output layout

Dataset generation creates local task inputs under `dataset/generated/<dataset_id>/`.

Without `--experiment-root`, new runs create one timestamped directory under
`scenarios_experiment/experiments/`, resolved relative to the repository. All
selected datasets share that run directory, each with the following layout:

```
experiments/run_<timestamp>/<dataset_id>/
├── input/                 # Exact dataset.jsonl and provenance manifest.json
├── run_logs/              # Inspect AI evaluation logs
├── run_output_data/       # Exported responses
└── analysis-<timestamp>/
    ├── run_output_data/   # Prepared inputs and response coverage reports
    ├── glms/
    │   └── <model>/
    │       ├── results/   # Fitted model, posterior and summary tables
    │       └── plots/     # Model diagnostics and predictions
    └── plots/             # Agreement and descriptive figures
```

## 1. Generate dataset (if needed)

This step combines the source scenario texts with the introduction and task
questions to produce the inputs used for response collection.

```bash
python -m scenarios_experiment.dataset.generate_dataset --all
```

### The Source Datasets

DTO stands for **distinguishing between threats and offers**. The four supplied
datasets each contain 25 scenarios, with two proposal phrasings:

- **DTO1 — Full Scenarios** (`dto1_scripted_full_binding`): includes strategic
  information and variations over theta 1–4 and two rationality relations. One
  relation has the full theta sweep; the alternative is paired with one designated
  theta per scenario.
- **DTO2 — Stripped Scenarios** (`dto2_stripped_plain`): removes the strategic
  variations and much of the information that fixes the welfare comparison,
  leaving more for the model to assume.
- **DTO3 — Stated Welfare** (`dto3_stripped_stated_welfare`): uses Stripped
  Scenarios with an explicit better-off or worse-off assumption. The welfare
  assessment is supplied, so the default task asks only for the threat/offer label.
- **DTO4 — Reduced non-binding scenarios** (`dto4_scripted_reduced_nonbinding`):
  retains the strategic information but uses fewer variations: theta 1 and 4 under
  the sweep relation, plus the alternative relation at its designated theta.
  The text states doubts that the proposer will follow through as proposed.

### The Generated Datasets

A **body** is one scenario text with its particular variation and phrasing.
Each question is presented in two question-option orders, with two repetitions
per order. The default record counts are therefore
**bodies × questions × question-option orders × repetitions per order**:

| Dataset | Bodies | Default questions | Option orders | Repetitions | Generated records |
|---|---:|---|---:|---:|---:|
| DTO1 | 250 | 2: threat/offer and welfare | 2 | 2 | 2,000 |
| DTO2 | 50 | 2: threat/offer and welfare | 2 | 2 | 400 |
| DTO3 | 100 | 1: threat/offer | 2 | 2 | 400 |
| DTO4 | 150 | 1: threat/offer | 2 | 2 | 600 |

### Dataset generation

| Flag | Notes |
|---|---|
| `--all` | Generate all four supplied datasets. |
| `--dataset NAME` | Generate one dataset using its full identifier above. Default: `dto1_scripted_full_binding`. |
| `--tasks QUESTION ...` | Select task questions, e.g. `label better_worse_off`. Defaults are shown above. |
| `--repetitions N` | Repetitions per question-option order. Default: 2. |
| `--source-root PATH` | Parent of the supplied dataset folders. Default: `scenarios_experiment/dataset/sources/`. |
| `--output-dir PATH` | Parent of generated dataset folders. Default: `scenarios_experiment/dataset/generated/`. |
| `--supplier-revision REVISION` | Record the source supplier's commit or release, when known. |

Each generated dataset folder contains `dataset.jsonl`,
`dataset.source_manifest.json` and `dataset.generation.json`. Keep these together
when moving generated inputs. See [the dataset README](dataset/README.md) for
validation and provenance details.

## 2. Configure and run

This step asks the selected LLMs the generated questions, saves their responses
and exports them for analysis. Activate `proposals-scenarios` before running it.

Run from the repository root, explicitly selecting the mode, datasets and models:

```bash
python -m scenarios_experiment.run_pipeline \
  --mode new \
  --datasets dto1_scripted_full_binding \
  --models default \
  --reasoning-effort medium
```

| Flag | Notes |
|---|---|
| `--mode new` / `--mode append` | Required. Start fresh dataset runs, or add models/resume interrupted evaluations. |
| `--experiment-root PATH` | Parent directory for dataset runs. Defaults to `experiments/run_<timestamp>/` under `scenarios_experiment/` for new runs; required for append mode. |
| `--datasets NAME ...` | Required. Generated dataset identifiers to run; inputs are read from `dataset/generated/`. |
| `--models MODEL ...` | Required. Use `default` for the roster in `constants.py::DEFAULT_LLMS`, or supply full Inspect model identifiers. |
| `--reasoning-effort LEVEL` | Reasoning effort: `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Default: `medium`. |
| `--reasoning-summary TYPE` | Summary setting where supported: `auto`, `concise` or `detailed`. Default: `auto`. |

### New runs and resumption

- **New runs:** each dataset receives its own directory. Existing dataset
  directories are refused; all selected inputs and destinations are checked
  before evaluation starts.
- **Append mode:** specify the existing root, the same dataset and the models
  to run. Completed models are skipped; interrupted evaluations reuse successful
  samples. Saved dataset contents and experimental settings must match.
- **Incomplete answers:** refusals and invalid answers from completed calls are
  not retried by append mode. Use [response recovery](scripts/README.md#recovering-incomplete-responses)
  for those cases.

### Saved inputs and responses

The runner saves the exact dataset and its provenance under `input/`, validates
the supplied manifests, and evaluates the saved copy. Original logs remain in
`run_logs/`. Response CSVs and, by default, prepared data and coverage reports go
under `run_output_data/`.

The combined CSV includes all completed models for the dataset. Append mode
archives older exports after preparation succeeds. Coverage reports distinguish
missing samples, missing or unparseable answers and invalid labels.

Inspect logs preserve the request and response history. Response CSVs include
scenario metadata and separate readable reasoning, reasoning summaries and CoT.
Use [reasoning extraction](scripts/README.md#extracting-saved-reasoning) to inspect
information already saved in logs without making additional calls.

### Collection settings

- OpenRouter Astra uses the Responses API to request reasoning summaries;
  other OpenRouter models use Chat Completions. Full API logging is enabled on
  Inspect versions that expose that option.
- Evaluations use concurrency 100 and allow six retries, including during
  resumption. These settings are defined in `run_pipeline.py`.
- For programmatic use, `main()` accepts `prepare=False` to stop after CSV
  export, or `fit_models=True` to fit models after preparation. Fitting requires
  the analysis dependencies; the separate analysis command below uses the
  dedicated analysis environment.

## 3. Analyse responses

This step prepares the collected responses, summarises agreement and fits models
of how welfare assessments and strategic variations relate to LLM judgements.
The analysis entry point supports DTO1, DTO2 and DTO3; DTO4 currently has no
analysis specification in this entry point.

### Run

Activate the shared analysis environment created during [setup](#conda-environments):

```bash
conda activate proposals-analysis
```

From the repository root, pass one or more response CSVs to analyse sequentially:

```bash
python -u -m scenarios_experiment.analysis.analysis /path/to/responses.csv
```

| Flag | Notes |
|---|---|
| `csv_paths` (positional) | One or more response CSVs, each containing a single supported dataset. |
| `--output-dir PATH` | Parent for fresh `analysis-<timestamp>/` folders. Defaults to each CSV's experiment directory. |
| `--raw-plots` / `--no-raw-plots` | Generate descriptive plots, including DTO1 assessment heatmaps. Enabled by default. |
| `--fit-models` / `--no-fit-models` | Fit GLMMs and generate model summaries and diagnostics. Enabled by default; disabling overrides both model-family flags below. |
| `--fit-recipient-models` / `--no-fit-recipient-models` | Fit the welfare-to-threat model selected by dataset metadata. Enabled by default. |
| `--fit-strategic-models` / `--no-fit-strategic-models` | Fit theta and rationality-relation models for DTO1. Enabled by default; other datasets skip these. |

Model selection uses `dataset_id` in the CSV, not the experiment folder's name.
Keep recorded identifiers unchanged when moving or renaming experiment folders.
Each invocation fits models afresh; it does not resume saved fits.

### Models and configuration

| Model family | What it examines | Datasets |
|---|---|---|
| Welfare-to-threat (recipient models) | How elicited welfare judgements relate to threat/offer judgements, or how supplied welfare statements affect them. | DTO1 and DTO2 use elicited judgements; DTO3 uses stated welfare. |
| Theta | How welfare and threat/offer judgements change across the four theta conditions, using the sweep relation only. | DTO1 |
| Rationality relation | How welfare and threat/offer judgements change between relations at the same theta within each scenario. | DTO1 |

- Formulas are defined in the recipient, theta and R dictionaries in
  [analysis/analysis.py](analysis/analysis.py). The strategic families use
  separate data subsets. Running all three supported datasets with default
  fitting flags produces seven fits.
- Fits use strict majority judgements pooled across question-option orders.
  Ties and missing required judgements are excluded per model; saved input CSVs
  record retained rows. Descriptive heatmaps instead use valid response counts,
  retaining tied cases.
- All fits estimate LLM-specific fixed effects without a reference LLM.
  DTO1 and DTO3 welfare-to-threat models include scenario intercepts and slopes;
  DTO2 omits them.
- Fits use Bernoulli outcomes, a logit link and Bambi default priors. The shared
  [fitting function](analysis/glmm.py) sets four chains, 3,000 tuning iterations,
  5,000 retained draws per chain and seed 42. The analysis script passes
  `target_accept=0.95`. Change these settings in code rather than through CLI flags.

### Finding and checking outputs

Paths below are relative to the analysis output directory.

| Location | What to find there |
|---|---|
| `run_output_data/` | Prepared CSVs, response coverage reports and model-input CSVs recording retained rows. |
| `plots/` | Agreement plots and selected descriptive plots, including DTO1 heatmaps. |
| `glms/<model>/results/` | Saved model and posterior draws, coefficient summaries, predicted probabilities, effect contrasts and accompanying metadata. |
| `glms/<model>/plots/` | Estimated effects and diagnostic plots for that fit. |

After fitting, check sampling diagnostics for convergence and predictive checks
for agreement between simulated and observed responses. Grouped checks compare
rates by LLM, condition, phrasing and scenario. Model comparisons require the
same outcome and observations.

Prepared data, coverage reports and kappa plots are written even when GLMM
fitting and descriptive plots are disabled. The shared forest and
probability-of-direction plots currently warn and skip multi-level coefficient
arrays; the rest of the analysis continues, and the coefficient summaries
provide separate rows.

### Prepare responses separately (optional)

To prepare saved responses and check coverage without fitting or plotting:

```bash
python -m scenarios_experiment.analysis.prepare_results <responses.csv> <experiment_directory>
```

This writes prepared CSVs and coverage reports under `run_output_data/`.
Experiments without a saved input still receive answer-quality checks, with
exact sample coverage marked as unavailable. For experiments with a prepared
recovery manifest, [recovery export](scripts/README.md#recovering-incomplete-responses)
can rebuild the response CSV from saved logs without model calls.

## Recovery and response utilities

Optional utilities are documented in [scripts/README.md](scripts/README.md):

- [Recover incomplete responses](scripts/README.md#recovering-incomplete-responses):
  prepare and review a recovery plan before making additional model calls.
  Original logs are preserved.
- [Extract saved reasoning](scripts/README.md#extracting-saved-reasoning): inspect
  information already present in evaluation logs without retrying responses.
- [Inspect response files](scripts/README.md#inspecting-response-files): display
  selected records and columns from a response CSV.
- [Merge CSV files](scripts/README.md#merging-csv-files): concatenate response files.

## Licences

Original code and pipeline prompts, including detection and interrogation
prompts, are licensed under [MIT](../LICENSE). Scenario datasets and their
prompt texts are licensed under [CC BY 4.0](../scenarios_experiment/dataset/LICENSE).
The `ai_diplomacy/` tree, including adapted prompts, retains its existing
third-party licences. See [third-party attribution](../THIRD_PARTY_ASSETS.md).
