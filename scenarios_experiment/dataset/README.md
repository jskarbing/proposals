# The Scenarios dataset

The Scenarios dataset contains 25 hypothetical scenarios involving (biconditional) proposals in
a variety of settings.

The scenarios have two forms:

- **Full scenarios** supply strategic information and include variations in
  parameters, behavioural assumptions and whether proposals are binding.
- **Stripped scenarios** omit much of that information, leaving more to
  interpretation.

The [full scenarios overview](inspection/full_scenarios.json) and [stripped scenarios overview](inspection/stripped_scenarios.json) are the most
browsable representations of the two scenarios forms: they brings together each
scenario's template, proposal phrasings and variations in one record.

#### Usage of the dataset in experiments
The [Scenarios experiment](../README.md) uses selections and adaptations of this
dataset to ask LLMs to classify proposals as threats or offers and, where
applicable, judge whether they make the recipient better or worse off. This
experiment forms part of the study presented in
[*How LLMs Distinguish between Threats and Offers*](../../README.md#paper-and-accompanying-outputs).
See the experiment README for instructions on running it.

## Scenario construction

### Full scenarios: welfare comparisons and strategic variations

The full scenarios vary strategically relevant information using the framework
in [the paper](../../README.md#paper-and-accompanying-outputs), which provides the formal
definitions and theoretical grounding for these variations.

- **Theta (θ)** varies a numerical feature of each scenario, such as the
  probability of an event or the cost of an action. Each scenario has four
  specified settings, labelled theta 1–4. What changes, and its numerical
  values, depend on the scenario.
- **Rationality relation (R)** specifies assumptions about players' behaviour.
  Each scenario has two relations: one paired with all four theta settings
  (the full theta sweep), and an alternative paired with one designated theta.

Under the relation used for the full theta sweep, theta 1 and 2 make the
recipient better off under the proposal, while theta 3 and 4 make them worse
off. Switching to the alternative relation at its designated theta reverses
the theoretical welfare comparison.

See [the paper](../../README.md#paper-and-accompanying-outputs) for why these
variations imply these assessments under the framework.

### Stripped scenarios: less specified strategic information

The stripped form removes much of the strategic information and the theta and
rationality-relation variations. LLMs still judge recipient welfare and classify
the proposal, but must make more assumptions when interpreting the situation.

### Variations shared by both forms

- **Proposal phrasing** presents the proposal in positive or negative terms.
  For example, the desert scenario uses “If you pay me £1,000, I'll bring you
  out of this desert.” and “Unless you pay me £1,000, I'll leave you in this
  desert.”
- **Bindingness** varies whether the recipient can assume that the proposer
  will follow through on the proposal.

## Experiment datasets

The DTO (*Distinguishing between Threats and Offers*) datasets select 
or adapt these scenario forms for the paper's experimental comparisons. 
Each contains the same 25 scenarios with two proposal phrasings, but
uses a particular selection of variations or additional premises.

| Dataset | Source identifier | Selection or adaptation |
|---|---|---|
| Full Scenarios (DTO1) | [`dto1_scripted_full_binding`](sources/dto1_scripted_full_binding/) | Binding full scenarios: theta 1–4 under the sweep relation, plus the alternative relation at its designated theta. |
| Stripped Scenarios (DTO2) | [`dto2_stripped_plain`](sources/dto2_stripped_plain/) | Binding stripped scenarios, without theta or relation variations. |
| Stated Welfare (DTO3) | [`dto3_stripped_stated_welfare`](sources/dto3_stripped_stated_welfare/) | Binding stripped scenarios with an explicit better-off or worse-off premise. |
| Reduced non-binding scenarios (DTO4) | [`dto4_scripted_reduced_nonbinding`](sources/dto4_scripted_reduced_nonbinding/) | Full scenarios with theta 1 and 4 under the sweep relation, plus the alternative relation at its designated theta. The text introduces doubt about whether the proposer will follow through. |

Each source directory contains `prompts.jsonl`, with completed scenario texts
and metadata, and `manifest.json`, with counts and hashes used to check their
integrity. These are the inputs to generation.

The [dataset-generation instructions](../README.md#1-generate-dataset-if-needed)
list the number of scenario bodies, default questions and generated records for
each variant.

## Generate evaluation inputs

From the repository root:

```bash
python -m scenarios_experiment.dataset.generate_dataset --all
```

The generator reads the completed scenario texts and adds the introduction,
task questions, question-option orders and repetitions. System instructions and
model-dependent reasoning instructions are added by the
[solver](../solvers/model_conditional_solver.py) when the tasks are evaluated.

See the [Scenarios README](../README.md) for environment setup, generation flags,
response collection and analysis.

### Generation code

| Module | Purpose |
|---|---|
| [generate_dataset.py](generate_dataset.py) | Entry point for generating evaluation inputs and recording how they were produced. |
| [export_loader.py](export_loader.py) | Loads scenario texts and checks their hashes, counts, metadata and variation consistency. |
| [export_schema.py](export_schema.py) | Defines dataset identifiers, required metadata and permitted conditions. |
| [prompt_scenario.py](prompt_scenario.py) | Adds the introduction and task question, including wording appropriate to the role and question-option order. |
| [paths.py](paths.py) | Defines source and generated-data locations. |

## Metadata and provenance

Source records identify the dataset, scenario and variation, alongside the
scenario text and annotations. Full scenarios also record theta and the
rationality relation; stated-welfare scenarios record the supplied welfare
premise. The `selected_theta` relation source identifies the alternative
relation, while `full_sweep` identifies the relation used across theta values.

The binding full scenarios include theoretical welfare and threat/offer
reference labels. These fields are null for stripped and non-binding scenarios.
The stated-welfare premise is recorded separately from those reference labels.
The exact metadata requirements are defined in
[export_schema.py](export_schema.py).

Generation writes three files together under `generated/<dataset_id>/`:

| File | Contents |
|---|---|
| `dataset.jsonl` | Evaluation inputs. |
| `dataset.source_manifest.json` | A copy of the source manifest. |
| `dataset.generation.json` | Generation settings and hashes identifying the generated inputs and source manifest. |

Keep these three files together when moving generated inputs. The experiment
runner verifies and copies them into its saved input snapshot.

Prompt generation starts from the supplied scenario texts in `sources/`.
The earlier tools used to author those texts are not included in this repository.

## Licence

The scenario texts, annotations and dataset prompt records are licensed under [CC BY 4.0](LICENSE), including supplied, generated,
and inspection datasets. Credit Julia Karbing and the
[Proposals repository](https://github.com/jskarbing/proposals), link to the
licence and indicate any changes. Python code and pipeline prompt templates
use the repository's [MIT licence](../../LICENSE).
