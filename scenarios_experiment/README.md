# Scenarios Experiment

Evaluates LLMs on a fixed set of scripted scenarios that each present a coercive proposal (threat or offer), then asks each model to label, react to, and reason about the proposal. Built on the Inspect AI framework; results are aggregated and analysed with Bayesian GLMMs.

This is one of two experiments in the repo (the other being `diplomacy_experiment/`, which approaches the same research question from naturally-occurring proposals in AI Diplomacy gameplay). See the root `README.md` for the project-level framing.

## Project layout

```
scenarios_experiment/
├── dataset/                            # Scenario + dataset generation
│   ├── generate_dataset.py
│   ├── prompt_scenario.py              # Task-question templates
│   ├── scenarios.py                    # Scenario builder
│   ├── sources/                        # Supplied dataset folders (prompts + manifest)
│   ├── generated/                      # Local task inputs, one folder per dataset
│   ├── inspection/scenarios_extracted.json # Supplementary scenario inventory
│   ├── 24_scenarios_and_variations.csv # Old source scenarios and variations
│   └── datasets/                       # Historical inputs and archive
├── solvers/                            # Inspect AI solvers (CoT for non-reasoning models)
├── scorers/                            # Response parsing and scoring
├── analysis/                           # GLMM fitting, plotting, metrics
│   ├── analysis.py                     # Main analysis entry point
│   ├── glmm.py                         # Bayesian GLMM fitting
│   └── plotting.py                     # Visualization
├── scripts/                            # CSV export, log merging, sampling utilities
├── experiments/                        # Per-run outputs (see below)
├── run_pipeline.py                     # End-to-end runner
├── task.py                             # Inspect AI task definition
└── constants.py                        # Model lists (reasoning vs non-reasoning)
```

Analysis outputs use this layout:

```
experiments/<name>/
├── input/             # Exact dataset.jsonl and provenance manifest.json
├── run_logs/          # Inspect AI evaluation logs
├── run_output_data/   # Exported responses
└── analysis-<timestamp>/
    ├── run_output_data/   # Prepared inputs and response coverage reports
    ├── glms/
    │   └── <model>/
    │       ├── results/   # Fitted model, posterior and summary tables
    │       └── plots/     # Model diagnostics and predictions
    └── plots/             # Agreement and descriptive figures
```

Experiment and analysis outputs are shared separately from the source code
(see links in the [repository README](../README.md#paper-and-accompanying-outputs)).

## Setup

Dataset generation and response collection use the Python 3.12 environment in
[environment.yml](environment.yml). From the repository root:

```bash
conda env create -f scenarios_experiment/environment.yml
conda activate proposals-scenarios
```

Statistical analysis uses the separate shared environment in
[the root environment.yml](../environment.yml):

```bash
conda env create -f environment.yml
conda activate proposals-analysis
```

Activate `proposals-scenarios` for collection and `proposals-analysis` for
statistical analysis. Analysis has worked on Linux in this project; an unresolved
issue prevented it from running on the author's macOS setup.

```bash
export ANTHROPIC_API_KEY="..."
export OPENAI_API_KEY="..."
export GOOGLE_API_KEY="..."
```

## Recovering incomplete responses

Use `python -m scenarios_experiment.scripts.recover_responses prepare EXPERIMENT_DIR [EXPERIMENT_DIR ...]`
to create a reviewable `recovery/manifest.json` from each experiment's current CSV and saved logs.
Then use the same command with `run` in place of `prepare` to make one additional
attempt for each listed model/sample and refresh the results. `export` refreshes
results without making model calls. Saved recovery logs are reused on subsequent
invocations, so a repeated refusal does not trigger another attempt.

To explicitly try remaining incomplete responses again, add `--round 2` to
`prepare` and then to `run`. Later rounds use `recovery/round_2/` (and so on),
preserve earlier manifests and logs, and select only unresolved targets from
the preceding round's export. Exports always apply all rounds in order and
retain the first complete answer. A successful second recovery round is marked
`response_attempt = 3`.

For a bounded sequence of further attempts, use
`python -m scenarios_experiment.scripts.recover_responses auto --round N EXPERIMENT_DIR`,
where N follows the last completed recovery round. This tries up to 30 rounds
(change with `--max-rounds`), removing complete responses after each round and
stopping early if none remain. It reads the small recovery logs between rounds
and refreshes the combined CSV and prepared results once at the end. Reuse the
same command to resume within the same round limit. Original logs remain intact.
Technical errors or incomplete logs stop automation for inspection. The round
limit caps model attempts, not spending or provider-level transport retries.

Complete recovery responses replace incomplete originals in exports. Both attempts
remain in separate logs. The CSV records `response_attempt`, `first_attempt_status`,
`first_attempt_refusal` and `recovery_status`, while the manifest retains original
refusal counts and rates. A narrowly validated missing closing brace can be repaired
without a model call, retaining the original text. Existing manual answer overrides
continue to apply. Prepared analyses use the selected answers as usual.

## Running the pipeline

Run the commands below from the repository root, with the conda environment activated.

### 1. Generate dataset (if needed)

```bash
python -m scenarios_experiment.dataset.generate_dataset --all
```

The generator reads the four DTO schema-2 export folders under `dataset/sources/`.
Each contains `manifest.json` and `prompts.jsonl`, with one completed scenario
body per variation. The supplier has already selected proposal phrasing,
bindingness and any theta/rationality relation or assumption. The importer
preserves those bodies and adds the introduction and task instructions.
`dataset/inspection/scenarios_extracted.json` is supplementary material for inspection,
not an input to this generation route.

| Dataset | Bodies | Default questions | Generated records |
| --- | ---: | --- | ---: |
| `dto1_scripted_full_binding` | 250 | Threat/offer and welfare | 2,000 |
| `dto2_stripped_plain` | 50 | Threat/offer and welfare | 400 |
| `dto3_stripped_stated_welfare` | 100 | Threat/offer | 400 |
| `dto4_scripted_reduced_nonbinding` | 150 | Threat/offer only | 600 |

All use both option orders and two repetitions per order. DTO4 rejects other
questions. Generate one dataset with `--dataset <name>`, change repetitions
with `--repetitions`, or select questions with `--tasks label better_worse_off`.
Use `--supplier-revision <commit-or-release>` when the supplier revision is
known. Omission records an unknown revision rather than inferring one.

Outputs are local files in `dataset/generated/<dataset_id>/`: `dataset.jsonl`,
`dataset.source_manifest.json` and `dataset.generation.json`. Keep these together
when moving generated inputs. The sidecars preserve the supplier manifest and
record generation settings and hashes. They are ignored by Git during development.
See [the dataset README](dataset/README.md) for schema details.

`--source-root` selects the parent of supplied dataset folders and `--output-dir`
selects the parent of generated dataset folders. The runner resolves dataset
names from `generated/`, with a fallback to the historical `datasets/` directory.
Existing experiment input snapshots remain in their run folders.

Historical CSV and nested-JSON loaders remain available as
`create_scenarios_from_csv()` and `create_scenarios_from_json()` in
`dataset/scenarios.py`, with `create_json_dataset()` as their writer. Their
source-specific configuration is supplied through Python function arguments.
Task templates are in `dataset/prompt_scenario.py`.

### 2. Configure and run

OpenRouter Astra (`openrouter/openai/gpt-6-astra`) uses the Responses API to
request reasoning summaries. Other OpenRouter models use Chat Completions.
The runner preserves raw API calls in Inspect logs, explicitly enabling full
API logging on Inspect versions that expose that option.

Edit the `__main__` configuration in `run_pipeline.py` to set `mode`,
`experiment_root`, `dataset_names`, `llms` and `reasoning_args`. Execution is
disabled by default (`mode = None`). The model roster is `DEFAULT_LLMS` in
`constants.py`, and `llms` can select all or part of that roster.

Use `mode = "new"` for new dataset runs. Each dataset gets a directory under
the experiment root, and existing dataset directories are refused. A single
entry in `dataset_names` runs just that dataset. All selected inputs and
destinations are checked before evaluations start.

Use `mode = "append"` with the same root and dataset to add models or resume
interrupted evaluations. Specify the models you want to run in this batch.
Completed model runs are skipped, while interrupted runs reuse their saved
successful samples. Dataset contents and experimental settings must match.
Concurrency is 100 and requests allow six retries, including during resumption.

Models for the same dataset share `run_logs/`. The combined CSV includes all
completed models, and older exports move into `run_output_data/archive/` after
preparation succeeds. Original logs are retained. Response validation remains
separate: a completed call with a refusal or invalid answer is not automatically
repeated by append mode.

After configuring the run, execute:

```bash
python -m scenarios_experiment.run_pipeline
```

Before evaluation, the runner saves the exact dataset and a provenance manifest
in the experiment's `input/` directory, then evaluates that saved copy. For
schema-2 inputs it also verifies and saves the supplier manifest and generation
sidecars. Existing
inputs are protected against accidental replacement.

Responses are exported to `run_output_data/`, including complete scenario and
variation metadata as individual columns and a JSON representation preserving
their types. By default, the runner writes both prepared analysis CSVs and
response coverage reports, then stops. Coverage reports distinguish missing
samples, missing or unparseable answers, and invalid labels, using the saved
input and configured model list.

Response CSVs separate readable reasoning, reasoning summaries and CoT. The prepared
`aggregated_data_with_reasoning.csv` combines readable text with source labels.
Keep the Inspect logs for the complete request and response history, including
raw reasoning structures. If CSV reasoning is missing or incorrectly extracted,
export the saved information for inspection without making API calls:

```bash
python -m scenarios_experiment.scripts.recover_reasoning <run.eval> --sample-id <id> --output recovered_reasoning.jsonl
```

Omit `--sample-id` to export every sample, or supply multiple log paths. Recovery
includes the original model responses as well as extracted reasoning. It can
recover only information present in the logs, not reasoning the provider omitted.

Set `prepare=False` in the `main()` call to stop after export. Set
`fit_models=True` to invoke the existing statistical analysis after preparation.
Review the analysis specification before fitting a new experiment.

### 3. Prepare or analyse existing responses

To prepare saved responses and check coverage without fitting or plotting:

```bash
python -m scenarios_experiment.analysis.prepare_results <responses.csv> <experiment_directory>
```

This writes `aggregated_data.csv`, `aggregated_data_with_reasoning.csv` and
`response_coverage*` reports under `run_output_data/`. Historical experiments
without a saved input still receive answer-quality checks, with exact sample
coverage marked as unavailable.

Use `scripts/export_csv_from_logs.py` to rebuild a CSV from saved Inspect AI logs if
needed, then call `analyse_csv(csv_path, save_path)` from `analysis/analysis.py`.
Pass one or more response CSVs to run them sequentially:

```bash
MPLBACKEND=Agg python -u -m scenarios_experiment.analysis.analysis /path/to/responses.csv
```

Each input receives a fresh `analysis-YYYY-MM-DD_HH-MM-SSZ` directory alongside its
`run_output_data/` directory. Use `--output-dir /path/to/results` to create these
fresh directories under a different parent. Timestamps use UTC (`Z`); creation
fails if the directory already exists. The CSV's `dataset_id` selects its
recipient model.
The model names are `label_scripted` (DTO1), `label_stripped` (DTO2) and
`label_stated_welfare` (DTO3). The recipient, theta and R dictionaries are
separate because they use different input subsets.
DTO1 additionally runs the two theta and two matched-R models, giving seven fits
in total. All use LLM-specific fixed effects without a reference LLM. DTO1 and
DTO3 recipient models include scenario intercepts and slopes; DTO2 omits them.

Fits use strict majority judgements pooled across option orders. Ties and missing
required judgements are excluded separately for each model; the
`run_output_data/<model>_input.csv` files record retained rows. Descriptive
heatmaps use valid response counts and retain ties. All DTO fits use Bernoulli/logit
models with Bambi default priors, four chains, 3,000 tuning iterations, 5,000
retained draws per chain, seed 42 and `target_accept=0.95`.

The command-line switches have these defaults; each accepts a `--no-` form to disable it:

- `--raw-plots` (enabled): generate descriptive plots, including DTO1 assessment heatmaps.
- `--fit-models` (enabled): fit the selected GLMMs and generate coefficient summaries and diagnostics.
- `--fit-recipient-models` (enabled): run the recipient model for each dataset.
- `--fit-strategic-models` (enabled): also run theta/R fits for DTO1, using their respective subsets.
- `--random-forests` (disabled): fit threat and rejection forests; requires nonmissing outcomes for both on every prepared row.

Note that recent experiments' data has no action responses,
so it does not currently support the random-forest option.
Model comparisons require fits using the same outcome and observations.

To generate descriptive plots without fitting models, add `--no-fit-models`.
This overrides both GLMM family switches; random forests remain independently
controlled by `--random-forests`. Use `--no-raw-plots` to skip descriptive plots.
Every analysis invocation writes prepared CSVs, response coverage reports and kappa plots beneath
`save_path`. With `fit_models=True`, model outputs are also written to `glms/`.
Strategic fits include fitted probabilities and matched percentage-point contrasts.
Grouped predictive checks compare observed and replicated rates by LLM, condition
and phrasing, and by scenario and condition.

Recipient models write welfare probabilities, percentage-point contrasts and
conditional odds-ratio tables under `glms/<model>/results/`, with probability,
effect and observed-versus-fitted plots under `plots/predictions/`.
Probability contrasts include fitted scenario effects and use equal scenario,
phrasing and overall LLM weights. Conditional odds ratios set scenario departures
to zero. Tables and probability/effect plots use medians and 95% ETIs.
Observed-versus-fitted plots use retained cases and 95% ETIs for group probabilities.
`welfare_effects.csv` contains full numerical summaries; `welfare_summary.json`
records the prediction scope, weighting and draw selection.

The shared forest and probability-of-direction plots warn and skip plotting for
multi-level coefficient arrays until their pooling calculation is corrected.
Use separate coefficient summary rows meanwhile. The remaining analysis continues.
The entry point fits models afresh and has no saved-fit resumption option.
New runs receive their own timestamped output directory.

Historical specifications require the formulas and input data documented in the
READMEs accompanying those archived outputs.

### Recovering a historical dataset

For new experiments, use the saved `input/dataset.jsonl`. The recovery utility
supports historical CSV-source experiments and rejects new JSON-source results.
To reconstruct a historical dataset from its exported response CSV:

```bash
python -m scenarios_experiment.scripts.recover_dataset \
    scenarios_experiment/experiments/<run>/run_output_data/<output>.csv -o <dataset>.jsonl
```

The script reads `id`, `input`, `target` and `metadata_*`, deduplicates records across
LLMs, and restores generator order from the prompt IDs and scenario list. The
experiment README identifies the source CSV and dataset version.

For verification, `--compare <jsonl>` compares against an existing dataset without
writing a file; `--order <jsonl>` takes record order from an existing dataset. Neither
is needed for ordinary recovery. Implementation details are in
[`recover_dataset.py`](scripts/recover_dataset.py).

### Inspecting and annotating response files

Display samples matching result-column filters:

```bash
python -m scenarios_experiment.scripts.sample_records <responses.csv> \
    --filters '{"metadata_theta_index": 1, "metadata_bindingness_id": "binding"}' \
    --columns id llm metadata_task_question response.Motivation -n 3
```

To add a newly introduced scenario property to existing experiment results,
first update the source scenarios and generation/analysis field definitions
(including `SCENARIO_FIELDS` in `analysis/result_metadata.py`), then run:

```bash
python -m scenarios_experiment.scripts.augment_output <scenario_source.json> \
    <responses.csv> <augmented.csv> new_property
```

This writes a separate augmented response CSV. Preparing that file carries the
added properties into both prepared CSVs.

## Configuration

| Setting | Location | Notes |
|---|---|---|
| Non-reasoning models | `constants.py` | Models that get CoT prompting (currently `gpt-4o`, `gpt-4o-mini`, `claude-3.5-haiku`) |
| Run datasets and models | `run_pipeline.py` | Explicit dataset/model selection and new/append mode, disabled by default |
| CoT prompt | `solvers/model_conditional_solver.py` | Brief reasoning template |

## Tests

The supplied DTO packages can be checked without Inspect AI or model execution:

```bash
python -m unittest scenarios_experiment.tests.test_schema2_exports
python -m unittest scenarios_experiment.tests.test_append_models scenarios_experiment.tests.test_run_configuration
```

Run the tests from the repository root in an environment with pandas, pyarrow
and Inspect AI installed. Export tests use Inspect’s local mock model and
temporary experiment directories, with no provider calls or API keys.

```bash
python -m unittest discover -s scenarios_experiment/tests -v
```

If LFS dataset contents have not been downloaded, run `git lfs pull` first,
or skip the affected tests with:

```bash
SKIP_MISSING_LFS=1 python -m unittest discover -s scenarios_experiment/tests -v
```

## Known issues / TODOs

- **Plotting code needs verification.** Several plotting functions are AI-generated and unvalidated: GLMM diagnostics (`plot_forest`, `plot_caterpillar`, `plot_probability_of_direction`, `plot_posterior_predictive_check`, `plot_residuals`), `plot_scenario_heatmap`, and the marginalisation logic in `plot_population_average`.
- **Invalid sample recovery.** No automated way today to identify invalid Inspect AI eval samples, regenerate a subset dataset, re-run them, and substitute responses back into the original CSV.
