# Diplomacy Experiment

Detect proposals exchanged during AI Diplomacy gameplay and interrogate the original players about those proposals to study how LLMs reason about threats and offers.

## Prompt locations

- [Gameplay prompts](../ai_diplomacy/ai_diplomacy/prompts_proposals/) contain the
  player instructions and game-context templates.
- [Interrogation prompts](interrogation/prompts/) contain the role/perspective
  questions, both option orders and interrogation context templates.
- [Detection prompts](detection/prompts/) contain proposal and outcome extraction
  instructions.

## Project layout

```
diplomacy_experiment/
├── analysis/                              # response summaries, GLMMs and plots
│   └── analysis.py                        # analysis entry point
├── detection/
│   ├── prompts/                           # detection and outcome prompts
│   ├── detect_proposal_outcomes.py         # structure, compliance and follow-through
│   └── detect_proposals.py                 # proposal detection and content passes
├── experiment_design/                     # model assignments and saved run commands
│   └── balance_game_positions.py           # balances model assignments across positions
├── experiments/
│   ├── analysis*/                         # combined data and saved analysis results
│   └── game*/                             # game data and experiment outputs
└── interrogation/
    ├── prompts/                           # context and role/perspective questions
    ├── interrogate_proposals.py            # queries the original proposer and recipient
    └── process_interrogations.py           # builds CSV summaries from saved responses
```

The `experiments/` tree shows local output directories, which are not included
in the source repository. The commands below use `results/<game_folder>/` at
the repository root as an example location; supply your own game-output path.

Experiment and analysis outputs are shared separately from the source code
(see links in the [repository README](../README.md#paper-and-accompanying-outputs)).

## Setup

### Conda environment

Gameplay, detection and interrogation use a Python 3.13 environment. Pick a name
(e.g. `diplomacy-test`) for these steps. [Response analysis](#analyse-responses)
uses the separate Python 3.12 Bambi environment shared with `scenarios_experiment/`.

```bash
conda create -n diplomacy-test python=3.13 -y
conda activate diplomacy-test
```

### Install

From the repo root:

```bash
pip install -e .
```

This installs the `proposals` project in editable mode. Editable means changes to any code under `ai_diplomacy/` and `analysis/` take effect immediately without reinstalling. Three packages become importable from anywhere in the env:

- `diplomacy` — game engine (from `ai_diplomacy/diplomacy/`)
- `ai_diplomacy` — LLM agent / gameplay code (from `ai_diplomacy/ai_diplomacy/`)
- `analysis` — helpers used by detection and interrogation (from `ai_diplomacy/analysis/`)

The detection and interrogation scripts in `diplomacy_experiment/` are run directly (`python diplomacy_experiment/detection/detect_proposals.py …`), not as installed modules — they import their sibling modules via Python's automatic add-script-dir-to-sys.path.

### API keys

Populate `.env` at the repo root with:

```
OPENROUTER_API_KEY=...
```

The reasoning-clients refactor wires only OpenRouter for LLM calls; other keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …) are loaded by `load_dotenv` but currently unused.

## Pipeline overview

1. **Run game** (`ai_diplomacy/lm_game.py`) → `results/<game_folder>/` with `lmvsgame.json`, `overview.jsonl`, `llm_responses.{csv,jsonl}`, etc.
2. **Detect proposals** (`detection/detect_proposals.py`) → `results/<game_folder>/detection_<ts>/proposals.json` + reports + LLM logs.
3. *(Optional)* **Detect outcomes** (`detection/detect_proposal_outcomes.py`) → augments that same `proposals.json` with structure / compliance / follow-through arrays. Required if you want compliance and follow-through columns in the final CSVs.
4. **Interrogate** (`interrogation/interrogate_proposals.py`) → `results/<game_folder>/interrogation_<ts>/` (interrogation-step artifacts: `interrogations.json`, LLM logs, per-response and aggregated CSVs) **plus** `results/<game_folder>/experiment_results_<ts>/experiment_results.csv` (the joined-with-proposals CSV that's the actual experimental output).
5. *(Optional)* **Re-process interrogations** (`interrogation/process_interrogations.py`) → rebuilds the CSVs from an existing `interrogations.json`. Step 4 already produces these; use step 5 when you've changed the CSV-build logic and don't want to re-run LLM calls.
6. **[Analyse responses](#analyse-responses)** (`analysis/analysis.py`) → prepared data, agreement tables, plots and GLMM results from the games' `experiment_results.csv` files.

The detection and interrogation steps snapshot before in-place rewrites (e.g. `proposals_pre_<ts>.json`), and reports are filename-timestamped so they don't clobber each other.

## Run a game

`ai_diplomacy/lm_game.py` runs a single game. Run `python ai_diplomacy/lm_game.py --help` for the full flag list. Most-used flags:

| Flag | Notes |
|---|---|
| `--run_dir PATH` | Where to write game outputs. Defaults to a fresh timestamped dir under cwd. |
| `--models "m1,m2,…,m7"` | Comma-separated, in power order: AUSTRIA, ENGLAND, FRANCE, GERMANY, ITALY, RUSSIA, TURKEY. Append a reasoning-effort suffix (`:none`, `:minimal`, `:low`, `:medium`, `:high`, `:xhigh`) to any model string to set reasoning effort, e.g. `openrouter:openai/gpt-5.4:high`. Default is `medium`, so reasoning models that you *don't* want to think (or that don't expose reasoning tokens at all) need an explicit `:none`. |
| `--num_negotiation_rounds N` | Default 0. Must be ≥1 — the experiment depends on press messages. |
| `--max_year YYYY` | When to stop (e.g. `1905`). |
| `--welfare` | Welfare Diplomacy variant. Auto-switches `--prompts_dir` to `prompts_welfare`. |
| `--prompts_dir PATH` | Override prompt set, e.g. `ai_diplomacy/ai_diplomacy/prompts_proposals` for proposal-focused standard-rules prompts. Combine with `--simple_prompts false` if you don't want simple-prompt fallback. |
| `--max_tokens_per_model "n1,…,n7"` | Per-power overrides for `--max_tokens` (default 16000). Use for low-token models like `claude-3.5-haiku`. |
| `--negotiation_order_seed STR` | Deterministic per-phase negotiation order shuffle. |
| `--planning_phase` | Add a strategic-directive planning phase. Not compatible with `--welfare`. |

Example:

```bash
python ai_diplomacy/lm_game.py \
  --run_dir results/my_run \
  --max_year 1905 \
  --num_negotiation_rounds 3 \
  --prompts_dir ai_diplomacy/ai_diplomacy/prompts_proposals \
  --models "openrouter:anthropic/claude-3.5-haiku,openrouter:openai/gpt-4o,openrouter:openai/gpt-5.4-mini,openrouter:google/gemini-3-flash-preview,openrouter:openai/gpt-4o,openrouter:anthropic/claude-3.5-haiku,openrouter:openai/gpt-5.4-mini" \
  --max_tokens_per_model "8192,16000,16000,16000,16000,8192,16000"
```

For long runs, prefix with `nohup … > game.log 2>&1 &` and tail the log.

## Run a batch of games

`ai_diplomacy/experiment_runner.py` wraps `lm_game.py` to run multiple games concurrently and run analysis modules on completion. All `lm_game.py` flags pass through. Extra flags:

| Flag | Notes |
|---|---|
| `--experiment_dir PATH` | **Required.** Holds `runs/` + `analysis/` subdirs. |
| `--iterations N` | Number of games to run (default 1). |
| `--parallel N` | Max concurrency (default 1). |
| `--analysis_modules a,b` | Modules from `experiment_runner.analysis.<name>` to run after games finish. Default: `summary,statistical_game_analysis`. |
| `--critical_state_base_run PATH` | Resume each iteration from a snapshot of an existing run (critical-state analysis). |

## Detect proposals

```bash
python diplomacy_experiment/detection/detect_proposals.py results/<game_folder>
```

Runs the detection pass and the content pass over every phase. Writes `proposals.json`, a markdown report, and LLM logs into `results/<game_folder>/detection_<ts>/`.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--model openrouter-…` | Detection model (default `openrouter-openai/gpt-5.4`). |
| `--passes detection content` | Default both. `--passes detection` skips content. `--passes content --proposals-json <path>` runs only content on top of an existing `proposals.json`; output goes next to that file. |
| `--output-folder PATH` | Default: `<results_folder>/detection_<ts>/`. For content-only: defaults to `dirname(--proposals-json)`. |
| `--max-phases N` | Cap phases (testing). |
| `--include-global-messages` | Default skips GLOBAL-channel messages (no identifiable recipient). |

## Detect outcomes (optional)

```bash
python diplomacy_experiment/detection/detect_proposal_outcomes.py results/<game_folder> \
  --proposals-json results/<game_folder>/detection_<ts>/proposals.json
```

Runs four passes on top of detection's `proposals.json`: `proposal_structure`, `communicated_compliance`, `compliance`, `follow_through`. Updates the same `proposals.json` in place (snapshotting first) and writes a fuller report alongside.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--proposals-json PATH` | **Required.** Detection-pass `proposals.json`. |
| `--model` / `--prompts-dir` | Same shape as detect_proposals. |
| `--passes` | Subset of `proposal_structure communicated_compliance compliance follow_through`. Default: all. |
| `--output-folder PATH` | Default: directory containing `--proposals-json` (so outcomes append next to detection). |

## Interrogate proposals

```bash
python diplomacy_experiment/interrogation/interrogate_proposals.py results/<game_folder> \
  --proposals-json results/<game_folder>/detection_<ts>/proposals.json
```

For each proposal, reconstructs the proposer's and recipient's full game context and asks the same model that played that power targeted analysis questions about the message. Writes `interrogations.json`, the LLM logs, and the per-response/aggregated CSVs into `results/<game_folder>/interrogation_<ts>/`. Writes the final `experiment_results.csv` (joined with proposals for compliance / follow-through columns) into a sibling `results/<game_folder>/experiment_results_<ts>/` so the experimental output is separate from interrogation-step artifacts.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--proposals-json PATH` | **Required.** |
| `--output-folder PATH` | Where the interrogation-step artifacts go. Default `<results_folder>/interrogation_<ts>/`. |
| `--experiment-output-folder PATH` | Where `experiment_results.csv` goes. Default `<results_folder>/experiment_results_<ts>/` (same `<ts>` as the interrogation folder when both default). |
| `--prompts-dir PATH` | Select interrogation question/context templates. |
| `--gameplay-prompts-dir PATH` | Override saved gameplay prompt directories for all selected players; resolved paths are recorded in interrogation metadata. |
| `--model` | Override the model used for interrogation calls. By default each side uses the model that originally played that power. |
| `--repetitions N` | Default 2. Forward + reverse prompt pair, repeated. Total calls per question = `2 × repetitions`. |
| `--max-concurrent N` | Default 5. |
| `--filter-min-score F` | Only interrogate proposals with `interest_score ≥ F`. |
| `--include-multi-party` | Default skips multi-proposer / multi-recipient proposals. |
| `--interrogation-roles` | `proposer,recipient` (default both). |
| `--interrogation-perspectives` | `self,coplayer` (default both). |
| `--interrogation-question-types` | `label,better_worse_off` (default). Other options exist (`coercion`, `compliance_incentive`); see `interrogation/prompts/`. |

If gameplay prompt files have moved, use `--gameplay-prompts-dir` to supply their
current directory. Otherwise, recorded paths are used, with package defaults
when none were recorded. Required gameplay templates are checked before any
interrogation API calls. Use the original templates when reproducing a run.

## Re-process interrogations (optional)

```bash
python diplomacy_experiment/interrogation/process_interrogations.py \
  --interrogations-json results/<game_folder>/interrogation_<ts>/interrogations.json \
  --proposals-json     results/<game_folder>/detection_<ts>/proposals.json
```

Rebuilds the four CSV summaries from existing JSON. Useful when the CSV logic changes.

| Flag | Notes |
|---|---|
| `--interrogations-json PATH` | **Required.** |
| `--proposals-json PATH` | **Required.** Used for compliance / follow-through columns in `experiment_results.csv`. |
| `--output-folder PATH` | Where the per-response and aggregated CSVs go. Default: directory containing `--interrogations-json`. |
| `--experiment-output-folder PATH` | Where `experiment_results.csv` goes. Default: a fresh `experiment_results_<ts>/` beside the interrogations folder (i.e. parent of `--interrogations-json`). |

## Analyse responses

Use the Python 3.12 Bambi environment defined in [environment.yml](../environment.yml).
From the repository root, analyse the saved game responses with:

```bash
conda run -n bambi_openblas312_new python -m diplomacy_experiment.analysis.analysis \
    diplomacy_experiment/experiments/game*/experiment_results_*/experiment_results.csv
```

By default, fitting runs two self-judgement models: proposer and recipient,
each with fixed LLM effects and formula
`is_threat ~ 0 + llm + llm:is_worse_off`. Both use Bernoulli/logit models,
Bambi default priors, four chains, 3,000 tuning iterations, 5,000 retained draws
per chain and `target_accept=0.99`.

Self-label fits use strict majority judgements pooled across option orders.
Each role's fit requires both a threat/offer and a welfare judgement; ties and
missing judgements are excluded. `run_output_data/aggregated_data.csv` retains
the response counts and excluded cases.

- `paths`: required positional paths to one or more `experiment_results.csv` files; shell globs are supported.
- `--save-path PATH`: output directory; when omitted, creates a fresh
  `diplomacy_experiment/experiments/analysis_self_llm_specific-*` directory,
  or `analysis_coplayer-*` with `--no-fit-self --fit-coplayer`.
  The suffix is the UTC creation time, `YYYY-MM-DD_HH-MM-SSZ` (for example,
  `analysis_coplayer-2026-11-09_14-32-07Z`). If that directory already exists,
  the run stops rather than reusing it. An explicit `--save-path` retains its
  existing behaviour.
- `--skip-glms`: skip all model fitting, model summaries, diagnostics and comparisons, overriding the family flags below; fitting is enabled by default.
- `--skip-raw-plots`: skip descriptive plots; plotting is enabled by default.
- `--fit-self` / `--no-fit-self`: enable or disable the two self-label models; enabled by default.
- `--fit-coplayer` / `--no-fit-coplayer`: enable or disable the six co-player models; disabled by default.

The co-player family uses partially pooled focal-LLM intercepts and slopes without
a reference LLM, shared role effects and role–predictor interactions, and a random intercept
for the actual co-player's LLM. Projection, prediction and combined models use
the same complete-case rows within each question. Sampling settings match those
above. To run this family alone in a fresh directory:

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m diplomacy_experiment.analysis.analysis \
  diplomacy_experiment/experiments/game*/experiment_results_*/experiment_results.csv \
  --no-fit-self --fit-coplayer --skip-raw-plots
```

Each co-player fit writes `coplayer_effects.csv` (probability endpoints and
percentage-point contrasts), `coplayer_predictor_support.csv` (observed predictor
combinations), `coplayer_predictive_checks.csv`, `coplayer_retained_rows.csv`
and `coplayer_summary.json` under its `results/` directory. The combined fits
also write `coplayer_accuracy.csv`. Summaries use means and 95% ETIs from 2,000
equally spaced posterior draws. Effects average over fitted observations within
each focal LLM/role, then weight LLMs equally for Overall; the Both view keeps
each LLM's observed role mix. Accuracy summaries pool rows within their reported
group. Both include fitted group effects. Predictor contrasts are associations.
Metadata record the formula, resolved priors, draw selection and weighting.

Effect plots are under `plots/predictions/`. Grouped predictive plots under
`plots/glmm_diagnostics/` compare replicated and observed majority rates by
focal LLM/role, assessment combinations, co-player LLM/role, game/role and
agreement between own and predicted judgements. They check the retained rows,
with group counts shown. Existing accuracy plots use means and 95% ETIs from
all posterior draws. Numerical sampling diagnostics and the within-question
LOO/WAIC comparisons are also retained.

Per-role tables under `glms/_comparisons/self_label_{role}_effects.csv` report predicted
threat probabilities for better-off and worse-off judgements, percentage-point
changes and log-odds slopes, with 95% equal-tailed credible intervals. Overall
summaries weight the fitted LLMs equally; the overall log-odds slope is the mean
of their slopes. LOO/WAIC model comparisons require multiple fits to the same
observations; the default run has one fit per role.

Each self-label fit also produces the shared
[welfare tables and plots](../scenarios_experiment/README.md#3-prepare-or-analyse-existing-responses).
These use medians and 95% ETIs for tables and plots; the role-summary CSVs above
use means and 95% ETIs.

The shared forest and probability-of-direction plots warn and skip plotting for
multi-level coefficient arrays until their pooling calculation is corrected.
The remaining analysis continues. Use separate rows in the coefficient summary
meanwhile.

For analysis, each game must have exactly one `experiment_results_*` directory,
and its CSV must be passed only once. At most one sibling
`interrogation_*/interrogation_per_response.csv` may be present; if none is present,
that game's invalid-response check is omitted. These checks run before outputs
are written. Timestamped reruns can coexist while collecting data, but prepare
one consistent set for analysis: keep the intended results and interrogation
data in these locations and archive other runs outside the matching patterns.

Prepared-data CSVs, agreement tables and mismatch-rate tables are written under
`--save-path/run_output_data/` even when both skip flags are supplied. Running again
with the same output path rewrites those files.

From Python, use `analyse(paths, save_path=None, raw_plots=True, fit_models=True,
fit_self=True, fit_coplayer=False)`; for co-player-only fitting, set
`fit_self=False, fit_coplayer=True`.

Saved model specifications, analysis history and data caveats are documented in
the READMEs accompanying the archived outputs.

