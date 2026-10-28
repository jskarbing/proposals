# Scenario dataset inputs

The four supplied DTO dataset folders under `sources/` contain `prompts.jsonl`
and `manifest.json`.
One JSONL record is one completed scenario body, with exactly `text` and
`metadata` at the top level. The receiver adds introduction, task question,
role-dependent question wording, option order and repetitions. It does not
recombine supplier alternatives. The supplementary `inspection/scenarios_extracted.json`
is for inspection only.

Generated task inputs live under `generated/<dataset_id>/`, with `dataset.jsonl`,
`dataset.source_manifest.json` and `dataset.generation.json` together. This
directory stays local and can be regenerated. The historical `datasets/`
directory and legacy CSV remain available for older workflows and saved runs.

## Datasets and run defaults

| Dataset ID | Family | Bindingness | Bodies | Receiver questions |
| --- | --- | --- | ---: | --- |
| dto1_scripted_full_binding | full | binding | 250 | label, better_worse_off |
| dto2_stripped_plain | stripped | binding | 50 | label, better_worse_off |
| dto3_stripped_stated_welfare | stripped | binding | 100 | label |
| dto4_scripted_reduced_nonbinding | full | not_binding | 150 | label only |

Each contains 25 scenarios and both proposal phrasings, without a tone factor.
DTO1 has full-sweep R at theta 1–4 and alternate R at its designated theta.
DTO4 has full-sweep R at theta 1 and 4 plus the designated alternate pair.
DTO3 has one stated welfare assumption, better or worse, in each body. DTO2
has no added assumption. Defaults use both option orders and two repetitions.

## Metadata

Required on every record:

```text
dataset_schema_version (integer 2)
dataset_id, scenario_family, scenario_id, scenario_title, scenario_number
variation_id, role, phrasing_id, bindingness_id, text_sha256
accepting_proposal_means, additional_comment, natural_threat_offer_reading
player_structure, symmetric, context, stakes, iterated_game
ground_truth_better_or_worse_off, reference_classification
```

`scenario_number` is a string. `role` is `Advisor` or `Actor`, `phrasing_id` is
`positive` or `negative`, and `natural_threat_offer_reading` is `threat` or
`offer`. Historical annotations retain their scenario-level scope. Preserve
categorical strings such as `No` and `Kind of`. Comments may be empty.

DTO3 additionally requires `assumption: stated_welfare` and
`assumption_version: better` or `worse`. Both fields are absent elsewhere.
Assumptions are experimental premises and do not populate reference labels.

Full-family records additionally require:

```text
theta_index (integer 1–4)
theta_chance_description, theta_chance_node, theta_node_kind
theta_boundary (finite number or null)
rationality_relation_source, rationality_relation_name
rationality_relation_theta_indices (array of integers)
rationality_relation_proposer_family, rationality_relation_proposer_subtype
rationality_relation_recipient_family, rationality_relation_recipient_subtype
rationality_relation_other_actor, rationality_relation_other_family
rationality_relation_other_subtype
```

Actor classifications may be null. The relation source is `full_sweep` or
`selected_theta`, where the latter means the alternate rationality relation.
The valid-index list preserves the original relation definition: `[1,2,3,4]`
for full sweep even in a reduced dataset, and one index for the alternate.
These fields are absent from stripped records.

For binding full records, theta 1/2 under full-sweep R has welfare `better off`
and classification `offer`, while theta 3/4 has `worse off` and `threat`.
Alternate R reverses this mapping. Both reference keys are explicitly null
for all stripped and non-binding records. The receiver validates and retains
these values without deriving replacement labels. Inspect targets remain empty.

`task_question` and `option_order` are receiver-owned and forbidden in supplier
metadata. Unsupported export versions and fields fail clearly. Historical CSV
and nested-JSON result contracts remain separate from this versioned schema.

## Identities and exact text

Full variation IDs are
`theta_{theta_index}_{rationality_relation_source}_{phrasing_id}_{bindingness_id}`.
Plain stripped IDs are `stripped_{phrasing_id}_{bindingness_id}_plain`.
Stated-welfare IDs are
`stripped_{phrasing_id}_{bindingness_id}_assumption_stated_welfare_{assumption_version}`.

The record identity is `(dataset_id, scenario_id, variation_id)`. Wording can
change without changing that semantic condition ID. Generated sample IDs are
prefixed by dataset identity, and analysis situation IDs also include dataset
identity. Within each scenario, source variation order is preserved.

`text_sha256` is the SHA-256 of the decoded text encoded directly as UTF-8.
No trimming, Unicode normalisation or line-ending conversion is applied.
The body hash identifies the supplied body, not the expanded model input.

## Manifest and provenance

Required manifest keys:

```text
schema_version: 2
dataset_id, project: DTO, scenario_family
variations_file: prompts.jsonl
variations_sha256, prompt_count, scenario_count: 25, bindingness_id
allowed_task_questions, task_question_included: false
profile, source_sha256, reference_label_basis
```

`allowed_task_questions` is `["label"]` for DTO4 and null for the others. Null
means no supplier restriction, not a request to run every question. The
reversed order `label_i` is generated downstream from the permitted `label`.
The supplier `profile` is opaque provenance, not a selection instruction.
`source_sha256` maps supplier-relative paths to hashes, without requiring those
source files to be installed here.

The loader checks exact file/body hashes, counts, conditions, identities,
scenario annotations and reference applicability. Semantic correctness of text
assembly remains the supplier's responsibility.

Generation creates a byte-identical `.source_manifest.json` sidecar and a
`.generation.json` sidecar with the generated-file hash, supplier-manifest hash,
selected questions, repetitions and supplied commit/release when known.
The runner verifies and copies both into the experiment input snapshot. An
unknown supplier revision remains null, with exact content hashes retained.

Raw response exports retain flat metadata and typed `metadata_json`. Prepared
outputs retain applicable columns and a situation-level typed metadata copy,
preserving explicit nulls and conditional absence. Pooled full/stripped tables
use nullable theta indices. Existing statistical specifications must be chosen
for the questions and factors actually present. Fitting remains opt-in.

## Offline checks

Run from the repository root in the experiment environment:

```bash
python -m unittest scenarios_experiment.tests.test_schema2_exports
python -m unittest scenarios_experiment.tests.test_dataset_paths
python -m unittest scenarios_experiment.tests.test_dataset_compatibility
```

The schema-2 checks use supplied packages and synthetic response CSVs. They
make no model calls. Historical nested-JSON generation tests use the frozen
`tests/fixtures/legacy_scenarios_extracted.json` fixture so inspection-source
updates do not redefine their compatibility baseline.
