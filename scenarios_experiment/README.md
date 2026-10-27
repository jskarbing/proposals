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
│   ├── scenarios_extracted.json        # Current source scenarios and variations
│   ├── 24_scenarios_and_variations.csv # Old source scenarios and variations
│   └── datasets/                       # Generated .jsonl files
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
├── run_output_data/   # Exported responses and aggregated analysis inputs
├── glms/
│   └── label_full/
│       ├── results/   # Fitted model, posterior and summary tables
│       └── plots/     # Model diagnostics and predictions
└── plots/             # Agreement and descriptive figures
```

See [the experiment index](experiments/README.md) for the saved runs, their design
changes and analysis-directory conventions.

## Setup

This experiment uses a different conda env from `diplomacy_experiment/` — Python 3.12 with bambi / pymc / arviz for Bayesian GLMM. **Linux only** — Mac has unresolved bambi/BLAS compatibility issues.

```bash
conda env create -f environment.yml
conda activate bambi_openblas312_new
```

API keys are read from the environment:

```bash
export ANTHROPIC_API_KEY="..."
export OPENAI_API_KEY="..."
export GOOGLE_API_KEY="..."
```

## Running the pipeline

Run the commands below from the repository root, with the conda environment activated.

### 1. Generate dataset (if needed)

```bash
python -m scenarios_experiment.dataset.generate_dataset
```

The generator reads `dataset/scenarios_extracted.json`. Each of its 25 scenarios
has five theta–rationality relation pairings: all four theta values with the
full-sweep rationality relation, plus the selected-theta rationality relation
with its designated theta. Crossing
these with two tones, two proposal phrasings and two bindingness choices produces
40 variations per scenario, or 1,000 situations. Bindingness phrasing matches
proposal phrasing.

Tone is optional in both JSON and CSV sources. Remove `{tone_modifier}` from
scenario templates together with the friendly and unfriendly tone fields to
omit that factor. Generation then produces each remaining combination once,
without tone metadata. With tone absent throughout, the default JSON design has
500 situations and 4,000 records. Existing sources with tone retain their output.
Result preparation accepts either design. When using `analysis.py`, choose model
formulas without `tone_id` for data that has no tone factor.

The default configuration asks threat/offer and better/worse-off questions, with
both option orders and two repetitions, producing 8,000 records in
`dataset/datasets/scenarios_full.jsonl`. Records contain the prompt, identifiers
and scenario/variation metadata.

Edit the configuration in `dataset/generate_dataset.py` to select scenarios,
variations and task questions. Repetitions are set through the
`create_json_dataset()` argument. The configuration also includes an example of
bindingness overrides for particular pairings. Question templates are in
`dataset/prompt_scenario.py`. Set `source_format = "csv"` to use the historical
CSV source and its baseline variations.

### 2. Configure and run

OpenRouter Astra (`openrouter/openai/gpt-6-astra`) uses the Responses API to
request reasoning summaries. Other OpenRouter models use Chat Completions.
The runner preserves raw API calls in Inspect logs, explicitly enabling full
API logging on Inspect versions that expose that option.

Edit the `__main__` configuration in `run_pipeline.py` to set `experiment_path`,
`dataset_name`, `llms`, and `reasoning_args`. Set `dataset_name` to
`scenarios_full` for the JSON-source dataset (the default). The
output path is the placeholder `scenarios_experiment/experiments/new_experiment`.

The default model roster is `DEFAULT_LLMS` in `constants.py`.

Choose a destination and model panel for the new run, then execute:

```bash
python -m scenarios_experiment.run_pipeline
```

Before evaluation, the runner saves the exact dataset and a provenance manifest
in the experiment's `input/` directory, then evaluates that saved copy. Existing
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
To run from the analysis file, edit these settings in its `__main__` block;
both paths are required, and the optional flags are shown with their defaults:

- `csv_path = None`: set the path to the response CSV to analyse.
- `save_path = None`: set the output directory for data, plots and model results.
- `raw_plots = False`: generate descriptive plots and scenario heatmaps when enabled.
- `fit_models = True`: fit the configured GLMMs, generate summaries and diagnostics, and compare models when at least two are fitted.
- `random_forests = False`: fit threat and rejection forests; requires nonmissing outcomes for both on every prepared row.

Note that recent experiments' data has no action responses,
so it does not currently support the random-forest option.
Model comparisons require fits using the same outcome and observations.

To generate descriptive plots without fitting models, call
`analyse_csv(csv_path, save_path, raw_plots=True, fit_models=False)`.
Every analysis invocation writes prepared CSVs, response coverage reports and kappa plots beneath
`save_path`. With `fit_models=True`, model outputs are also written to `glms/`.

Historical specifications require the formulas and input data documented in the
[experiment READMEs](experiments/README.md#reusing-saved-analyses).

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
| Default dataset | `run_pipeline.py` | `scenarios_full.jsonl` |
| CoT prompt | `solvers/model_conditional_solver.py` | Brief reasoning template |

## Tests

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
