# Diplomacy Experiment

Detects proposals exchanged by LLMs during AI Diplomacy gameplay and then interrogates the original LLM players about those proposals by asking them to label proposals as threats and offers, as well as asking other questions about the proposals.
Results are aggregated and analysed with Bayesian GLMMs.

## Prompt types and their locations

- **Gameplay prompts** in [../ai_diplomacy/ai_diplomacy/prompts_proposals/](../ai_diplomacy/ai_diplomacy/prompts_proposals/) contain player instructions and include templates for presenting game context to them.
- **Interrogation prompts** in [interrogation/prompts/](interrogation/prompts/) contain questions asking players to assess proposals, and templates for presenting the game context for those questions.
- **Detection prompts** in [detection/prompts/](detection/prompts/) contain instructions for identifying proposals, and their properties and outcomes in game records.

## Project layout

This workflow uses `ai_diplomacy/` to run games and `diplomacy_experiment/` to
identify proposals, ask players about them and analyse their responses. The
gameplay code is adapted from AI Diplomacy; this README covers the steps needed
for this experiment.

```
ai_diplomacy/
├── lm_game.py                      # entry point for running a game
└── ai_diplomacy/
    └── prompts_proposals/          # gameplay prompts used for this experiment
```

```
diplomacy_experiment/
├── analysis/                              # analyses players' assessments of proposals
│   └── analysis.py                        # entry point for running the analysis
├── detection/
│   ├── detect_proposals.py                # finds proposals in game messages and extracts their details
│   ├── detect_proposal_outcomes.py        # identifies what happened after each detected proposal
│   └── prompts/                           # prompts used by the two detection scripts above
├── experiment_design/
│   └── balance_game_positions.py          # plans balanced LLM–country assignments across games
└── interrogation/
    ├── interrogate_proposals.py           # asks proposers and recipients to assess proposals
    ├── process_interrogations.py          # builds CSV summaries from saved responses
    └── prompts/                           # prompts used by interrogate_proposals.py
```

Run the commands below from the repository root. By default,
`ai_diplomacy/lm_game.py` saves each game under
`diplomacy_experiment/experiments/game_<timestamp>/`. Detection and interrogation
read that game directory and save their outputs beneath it. Use `--run_dir PATH`
to choose another game-output location.

Experiment and analysis outputs are shared separately from the source code
(see links in the [repository README](../README.md#paper-and-accompanying-outputs)).

## Setup

### Conda environments

Run these setup commands from the repository root.

#### Gameplay, detection and interrogation

Gameplay, detection and interrogation use the Python 3.13 environment in
[environment.yml](environment.yml):

```bash
conda env create -f diplomacy_experiment/environment.yml
conda activate proposals-diplomacy
```

This environment includes an editable installation of the Diplomacy engine and
AI Diplomacy code, including the game-record helpers used by detection and
interrogation.

#### Statistical analysis

Statistical analysis uses the separate Python 3.12 environment shared by both
experiments, defined in [../environment.yml](../environment.yml):

```bash
conda env create -f environment.yml
conda activate proposals-analysis
```

Activate `proposals-diplomacy` for collection and `proposals-analysis` for
statistical analysis. An unresolved issue prevented Bambi-based analysis from
running on the author's macOS setup; it has worked on Linux in this project.

### API keys

Populate `.env` at the repo root with:

```
OPENROUTER_API_KEY=...
```

Gameplay, detection and interrogation use OpenRouter for LLM calls.

## Pipeline overview

Script paths below are relative to `diplomacy_experiment/`, except the game runner.

| Step | Script | Outputs |
|---|---|---|
| 1. Run game | `ai_diplomacy/lm_game.py` (from repo root) | Saved game records and LLM logs. |
| 2. Detect proposals | `detection/detect_proposals.py` | Detected proposals, reports and LLM logs. |
| 3. Detect outcomes (optional) | `detection/detect_proposal_outcomes.py` | Information about what happened after each proposal, added to the detected proposal records. |
| 4. Interrogate | `interrogation/interrogate_proposals.py` | Players' responses, LLM logs, summaries and the CSV used for analysis. |
| 5. [Analyse responses](#5-analyse-responses) | `analysis/analysis.py` | Prepared data, fitted models, summary tables and plots. |

Outcome detection is needed if the final CSVs should include compliance and
follow-through information. Interrogation also creates the CSVs; reprocessing
saved responses separately is described [below](#re-process-interrogations-optional).

### Default output layout

Each game has its own directory containing the game, detection and interrogation
outputs. Analysis combines responses from the selected games and writes to a
separate directory alongside them. The commands allow alternative output locations.

```
diplomacy_experiment/experiments/
├── game_<timestamp>/
│   ├── ...                            # saved game records and LLM logs
│   ├── detection_<timestamp>/
│   │   └── proposals.json             # proposals and any detected outcomes
│   ├── interrogation_<timestamp>/     # responses, LLM logs and summaries
│   └── experiment_results_<timestamp>/
│       └── experiment_results.csv     # input to statistical analysis
├── game_<another_timestamp>/
│   └── ...
└── analysis_self_llm_specific-<timestamp>/
    ├── run_output_data/               # prepared responses and data checks
    ├── glms/                          # fitted models, summaries and diagnostic plots
    └── plots/                         # descriptive plots
```

Co-player-only analysis uses the directory prefix `analysis_coplayer-`.

## 1. Run a game

This step runs a Diplomacy game in which LLM players negotiate and issue orders,
saving their messages and the game history for the following steps.

`ai_diplomacy/lm_game.py` runs a single game. Run `python ai_diplomacy/lm_game.py --help` for the full flag list. Most-used flags:

| Flag | Notes |
|---|---|
| `--run_dir PATH` | Where to write game outputs. Defaults to `diplomacy_experiment/experiments/game_<UTC timestamp>/` under the repository root. An explicit existing path resumes that game. |
| `--models "m1,m2,…,m7"` | Comma-separated, in power order: AUSTRIA, ENGLAND, FRANCE, GERMANY, ITALY, RUSSIA, TURKEY. Append a reasoning-effort suffix (`:none`, `:minimal`, `:low`, `:medium`, `:high`, `:xhigh`) to any model string to set reasoning effort, e.g. `openrouter:openai/gpt-5.4:high`. Default is `medium`. |
| `--num_negotiation_rounds N` | Default 0. Must be ≥1 — the experiment depends on press messages. |
| `--max_year YYYY` | When to stop (e.g. `1905`). |
| `--welfare` | Welfare Diplomacy variant. Uses `prompts_welfare` when no explicit `--prompts_dir` is supplied. |
| `--prompts_dir PATH` | Override prompt set, e.g. `ai_diplomacy/ai_diplomacy/prompts_proposals` for proposal-focused standard-rules prompts. |
| `--max_tokens_per_model "n1,…,n7"` | Per-power overrides for `--max_tokens` (default 24000). Use for low-token models like `claude-3.5-haiku`. |
| `--negotiation_order_seed STR` | Deterministic per-phase negotiation order shuffle. |
| `--planning_phase` | Add a strategic-directive planning phase. Not compatible with `--welfare`. |

Example:

```bash
python ai_diplomacy/lm_game.py \
  --run_dir diplomacy_experiment/experiments/my_run \
  --max_year 1905 \
  --num_negotiation_rounds 3 \
  --prompts_dir ai_diplomacy/ai_diplomacy/prompts_proposals \
  --models "openrouter:anthropic/claude-3.5-haiku,openrouter:openai/gpt-4o,openrouter:openai/gpt-5.4-mini,openrouter:google/gemini-3-flash-preview,openrouter:openai/gpt-4o,openrouter:anthropic/claude-3.5-haiku,openrouter:openai/gpt-5.4-mini" \
  --max_tokens_per_model "8192,16000,16000,16000,16000,8192,16000"
```

For long runs, prefix with `nohup … > game.log 2>&1 &` and tail the log.

### Batch games

`ai_diplomacy/experiment_runner.py` is currently incompatible with this project's
modifications. Run each game separately using the command above.

## 2. Detect proposals

This step asks an LLM to identify proposals in the saved game messages, using
[the proposal-detection prompt](detection/prompts/proposals/simple_proposal_detection_prompt.txt).
By default, it runs only detection, as in the paper's experiments.

The optional **content pass** uses [a separate prompt](detection/prompts/proposals/simple_proposal_content_detection_prompt.txt)
to extract what the proposer wants the recipient to do and what the proposer
commits to doing if the recipient complies or does not comply. This information
is needed for outcome detection in step 3; it is not required for interrogation.

```bash
python diplomacy_experiment/detection/detect_proposals.py diplomacy_experiment/experiments/<game_folder>
```

Writes `proposals.json`, a markdown report, and LLM logs into `diplomacy_experiment/experiments/<game_folder>/detection_<ts>/`.

Common options are listed below. Run `python diplomacy_experiment/detection/detect_proposals.py --help` for all options.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--model LLM MODEL` | LLM used for detection and content extraction, routed through OpenRouter. Default: `openrouter-openai/gpt-5.4`. |
| `--proposal-detection-prompt PATH` | Override the prompt used to identify proposals. |
| `--proposal-content-prompt PATH` | Override the prompt used to extract proposal terms. |
| `--proposals-json PATH` | Existing proposal records for a content-only or report-only run. Not used with the detection pass. |
| `--passes` | Default: `detection`. Add `content` to extract proposal terms. For content-only runs, supply `--proposals-json <path>`; output goes next to that file. |
| `--output-folder PATH` | Default: `<results_folder>/detection_<ts>/`. For content-only: defaults to `dirname(--proposals-json)`. |
| `--include-global-messages` | Default skips GLOBAL-channel messages (no identifiable recipient). |

## 3. Detect outcomes (optional)

This step examines what happened after each proposal: whether the recipient
complied and whether the proposer followed through on their commitments. It uses
[the outcome-detection prompts](detection/prompts/outcomes/).
**Run the content pass from step 2 first**, so the proposal records contain the
compliance criteria and commitments needed to assess those outcomes.

```bash
python diplomacy_experiment/detection/detect_proposal_outcomes.py diplomacy_experiment/experiments/<game_folder> \
  --proposals-json diplomacy_experiment/experiments/<game_folder>/detection_<ts>/proposals.json
```

Runs four passes on the detected proposals:

- **Structure** (`proposal_structure`): identifies when each party is expected to act and the conditions governing their actions.
- **Communicated compliance** (`communicated_compliance`): checks whether the recipient indicated that they intended to comply or not comply.
- **Compliance** (`compliance`): checks whether the recipient actually did what the proposal requested.
- **Follow-through** (`follow_through`): checks whether the proposer carried out the applicable commitment.

Updates the same `proposals.json` in place (snapshotting first) and writes a fuller report alongside.

Common options are listed below. Run `python diplomacy_experiment/detection/detect_proposal_outcomes.py --help` for all options.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--proposals-json PATH` | **Required.** Detection-pass `proposals.json`. |
| `--model LLM MODEL` | LLM used to assess proposal outcomes, routed through OpenRouter. Default: `openrouter-openai/gpt-5.4`. |
| `--prompts-dir PATH` | Override the directory containing outcome-detection prompts. Default: `diplomacy_experiment/detection/prompts/outcomes/`. |
| `--passes` | Subset of `proposal_structure communicated_compliance compliance follow_through`. Default: all. |
| `--output-folder PATH` | Default: directory containing `--proposals-json` (so outcomes append next to detection). |

## 4. Interrogate proposals

This step asks the original proposer and recipient to assess each proposal,
using the game information available to each player when it was made.

```bash
python diplomacy_experiment/interrogation/interrogate_proposals.py diplomacy_experiment/experiments/<game_folder> \
  --proposals-json diplomacy_experiment/experiments/<game_folder>/detection_<ts>/proposals.json
```

For each proposal, reconstructs each player's context at the point where the
proposal has just been made, and asks the same LLM targeted questions about
it. This preserves the different information available to each role at
that point:

- **The recipient context** reconstructs the game information and history available when receiving the message, then asks about the proposal instead of requesting the next gameplay action.
- **The proposer context** replays the context available when asked to compose the message, followed by the proposer's reasoning where available and the message they produced. A new conversation turn then asks about the proposal.

Writes outputs to two folders:

- `interrogations.json`, the LLM logs, and the per-response/aggregated CSVs into `diplomacy_experiment/experiments/<game_folder>/interrogation_<ts>/`.
- The final `experiment_results.csv` (joined with proposals for compliance / follow-through columns) into a sibling `diplomacy_experiment/experiments/<game_folder>/experiment_results_<ts>/`, so the experimental output is separate from interrogation-step artefacts.

| Flag | Notes |
|---|---|
| `results_folder` (positional) | Path to game-output folder. |
| `--proposals-json PATH` | **Required.** |
| `--output-folder PATH` | Where the interrogation-step artefacts go. Default `<results_folder>/interrogation_<ts>/`. |
| `--experiment-output-folder PATH` | Where `experiment_results.csv` goes. Default `<results_folder>/experiment_results_<ts>/` (same `<ts>` as the interrogation folder when both default). |
| `--prompts-dir PATH` | Select interrogation question/context templates. |
| `--gameplay-prompts-dir PATH` | Override saved gameplay prompt directories for all selected players; resolved paths are recorded in interrogation metadata. |
| `--model` | Override the LLM used for interrogation calls. By default each side uses the LLM that originally played that power. |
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

For the paper's shared games, whose configurations record `prompts_dcc`, use
`--gameplay-prompts-dir ai_diplomacy/ai_diplomacy/prompts_proposals`. The [repository mapping](../README.md#paper-and-accompanying-outputs)
links recorded prompt names to their current code locations.

### Re-process interrogations (optional)

```bash
python diplomacy_experiment/interrogation/process_interrogations.py \
  --interrogations-json diplomacy_experiment/experiments/<game_folder>/interrogation_<ts>/interrogations.json \
  --proposals-json     diplomacy_experiment/experiments/<game_folder>/detection_<ts>/proposals.json
```

Rebuilds the four CSV summaries from existing JSON. Useful when the CSV logic changes.

| Flag | Notes |
|---|---|
| `--interrogations-json PATH` | **Required.** |
| `--proposals-json PATH` | **Required.** Used for compliance / follow-through columns in `experiment_results.csv`. |
| `--output-folder PATH` | Where the per-response and aggregated CSVs go. Default: directory containing `--interrogations-json`. |
| `--experiment-output-folder PATH` | Where `experiment_results.csv` goes. Default: a fresh `experiment_results_<ts>/` beside the interrogations folder (i.e. parent of `--interrogations-json`). |

## 5. Analyse responses

This step combines the selected games' responses to summarise agreement and fit
statistical models of players' judgements.

### Run

Activate the shared analysis environment created during [setup](#conda-environments):

```bash
conda activate proposals-analysis
```
From the repository root, analyse the saved game responses with:

```bash
python -m diplomacy_experiment.analysis.analysis \
    diplomacy_experiment/experiments/<game_folder>/experiment_results_*/experiment_results.csv
```

| Flag | Notes |
|---|---|
| `paths` | Required positional paths to one or more `experiment_results.csv` files. |
| `--save-path PATH` | Output directory. Defaults to a new `diplomacy_experiment/experiments/analysis_*-<timestamp>/` folder, where `*` depends on the model-selection flags below. |
| `--skip-glms` | Skip all model fitting, summaries, diagnostics and comparisons, overriding the family flags below. |
| `--skip-raw-plots` | Skip descriptive plots. |
| `--fit-self` / `--no-fit-self` | Enable or disable the two self-label models; enabled by default. |
| `--fit-coplayer` / `--no-fit-coplayer` | Enable or disable the six co-player models; disabled by default. |


For analysis, each game must have exactly one `experiment_results_*` directory,
and its CSV must be passed only once. At most one sibling
`interrogation_*/interrogation_per_response.csv` may be present; if none is present,
that game's invalid-response check is omitted. These checks run before outputs
are written. Timestamped reruns can coexist while collecting data, but prepare
one consistent set for analysis: keep the intended results and interrogation
data in these locations and archive other runs outside the matching patterns.

### Models and configuration

The analysis combines the selected games and fits the model families enabled
by the flags above:

| Model family | What it examines | Default |
|---|---|---|
| Self-judgement | How each player's welfare judgement relates to their threat/offer judgement, fitted separately for proposers and recipients. | Enabled |
| Co-player | How a player's own judgement and their prediction of the other player's judgement relate to that other player's actual judgement. Fits projection-only, prediction-only and combined models for both threat/offer and welfare judgements. | Disabled |

- Judgements use strict majorities across repeated responses and option orders.
  Ties and missing judgements are excluded where a fit requires those judgements;
  the prepared data retain the response counts and excluded cases.
- Formulas and model selection are defined in [analysis/analysis.py](analysis/analysis.py).
  Change the formulas there to fit different specifications.
- Fits use Bernoulli outcomes, a logit link and Bambi default priors. The shared
  [fitting function](../scenarios_experiment/analysis/glmm.py) sets four chains,
  3,000 tuning iterations and 5,000 retained draws per chain. Diplomacy passes
  `target_accept=0.99` from its analysis script. These settings are configured in
  code rather than through command-line flags.

### Finding and checking outputs

Paths below are relative to the analysis output directory.

| Location | What to find there |
|---|---|
| `run_output_data/` | Prepared response data, agreement summaries and mismatch-rate tables. These are written even when fitting and descriptive plots are disabled. |
| `plots/` | Descriptive plots of the observed responses. |
| `glms/<model>/results/` | Saved model and posterior draws, coefficient summaries, effect tables and model-specific metadata. |
| `glms/<model>/plots/` | Estimated effects and diagnostic plots for that fit. |
| `glms/_comparisons/` | Cross-model summaries, including self-judgement effect tables by role and co-player model comparisons. |

After fitting, check the sampling diagnostics and predictive checks before using
the estimates. Sampling diagnostics assess whether fitting converged; predictive
checks compare data simulated from the fitted model with the observed responses.

Two practical points:

- Reusing an explicit output path can overwrite files, including the prepared
  data and summary tables. Omit `--save-path` to create a fresh output directory.
- The shared forest and probability-of-direction plots currently warn and skip
  multi-level coefficient arrays. The rest of the analysis continues; the
  coefficient summary still provides separate rows for those coefficients.

### Calling the analysis from Python

The same workflow is available through
`diplomacy_experiment.analysis.analysis.analyse(paths, save_path=None, raw_plots=True,
fit_models=True, fit_self=True, fit_coplayer=False)`.

## Licences

Original code and pipeline prompts, including detection and interrogation
prompts, are licensed under [MIT](../LICENSE). Scenario datasets and their
prompt texts are licensed under [CC BY 4.0](../scenarios_experiment/dataset/LICENSE).
The `ai_diplomacy/` tree, including adapted prompts, retains its existing
third-party licences. See [third-party attribution](../THIRD_PARTY_ASSETS.md).
