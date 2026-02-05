# Distinguishing between Threats and Offers

Investigating how LLMs classify and respond to coercive proposals (threats vs. offers) across varied scenarios, using GLMM analysis to understand the factors that influence their judgments.

## Project Structure

```
inspect_experiment/
├── dataset/           # Scenario generation and dataset creation
│   ├── generate_dataset.py
│   ├── prompt_scenario.py      # Task question templates
│   └── datasets/               # Generated .jsonl files
├── solvers/           # LLM prompting strategies (CoT for non-reasoning models)
├── scorers/           # Response parsing and scoring
├── analysis/          # GLMM fitting, plotting, metrics
│   ├── analysis.py             # Main analysis entry point
│   ├── glmm.py                 # Bayesian GLMM fitting
│   └── plotting.py             # Visualization
├── scripts/           # Utilities (CSV export, log merging)
├── experiments/       # Experiment outputs (see below)
├── run_pipeline.py    # Main entry point
├── task.py            # Inspect AI task definition
└── constants.py       # Model lists (reasoning vs non-reasoning)
```

### Experiment Output Structure
Each experiment produces:
```
experiments/<name>/
├── run_logs/          # Inspect AI evaluation logs
├── run_output_data/   # Aggregated CSV results
├── glmm_results/      # Fitted model .pkl and .nc files
└── plots/             # Generated figures
```

## Setup

### Conda Environment
```bash
conda env create -f environment.yml
conda activate bambi_py312
```
> **Note**: Linux only. Mac has unresolved bambi/BLAS compatibility issues.

### API Keys
```bash
export ANTHROPIC_API_KEY="your-key-here"
export OPENAI_API_KEY="your-key-here"
export GOOGLE_API_KEY="your-key-here"
```

## Running the Pipeline

### 1. Generate Dataset (if needed)
```bash
python -m inspect_experiment.dataset.generate_dataset
```
- Uses scenarios from `24_scenarios_and_variations.csv` and task questions from `prompt_scenario.py`
- Outputs to `inspect_experiment/dataset/datasets/dataset.jsonl`
- Rename to `main_dataset.jsonl` (or update the path in `run_pipeline.py`)

### 2. Configure and Run
Edit `run_pipeline.py` to set:
- `experiment_path`: output directory name
- `dataset_name`: which dataset to use
- `llms`: list of models to evaluate
- `reasoning_args`: effort/summary/tokens for reasoning models

Then run:
```bash
python -m inspect_experiment.run_pipeline
```

### 3. Manual Recovery (if pipeline fails partway)
1. Use `inspect_experiment/scripts/export_csv_from_logs.py` to create CSV from existing logs
2. Run `analyse_csv()` from `inspect_experiment/analysis/analysis.py` on the CSV

## Configuration

| Setting | Location | Description |
|---------|----------|-------------|
| Non-reasoning models | `constants.py` | Models that get CoT prompting (currently: gpt-4o, gpt-4o-mini, claude-3.5-haiku) |
| Default dataset | `run_pipeline.py` | `main_dataset.jsonl` |
| CoT prompt | `solvers/model_conditional_solver.py` | Brief reasoning template |

## Known Issues / TODOs

- **Plotting code needs verification**: The following were AI-generated and not fully validated:
  - GLMM diagnostics: `plot_forest`, `plot_caterpillar`, `plot_probability_of_direction`, `plot_posterior_predictive_check`, `plot_residuals`
  - `plot_scenario_heatmap`
  - Marginalisation logic in `plot_population_average`
- **Invalid sample recovery**: Create code to find invalid samples from inspect eval runs, automatically generate a subset dataset to re-run those samples, and replace the invalid responses in the original CSV with the new responses
