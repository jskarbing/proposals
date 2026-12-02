# Historical Scenarios files

Reference archive of earlier dataset definitions and utilities. These files
are outside the active pipeline; their imports and paths assume their original
locations and are not maintained here.

| File | Purpose |
| --- | --- |
| `24_scenarios_and_variations.csv` | Historical source scenarios and variation text. |
| `scenarios.py` | Builders for the historical CSV and nested JSON scenario formats. Originally in `scenarios_experiment/dataset/`. |
| `old_scenarios.py` | Earlier scenario definitions written directly in Python. |
| `datasets/` | Previously generated task datasets. |
| `recover_dataset.py` | Reconstructs historical CSV-derived task datasets from response exports. Originally in `scenarios_experiment/scripts/`; not a Diplomacy recovery tool. |
| `augment_output.py` | Adds scenario-wide annotations to a copy of a response CSV. Originally in `scenarios_experiment/scripts/`. This optional utility also supports newer response exports when supplied with a separate JSON annotation list. |

Current source exports live in `scenarios_experiment/dataset/sources/`; generation
writes to `scenarios_experiment/dataset/generated/`. Current experiment runs retain
the exact task dataset in their `input/dataset.jsonl`, so historical reconstruction
is unnecessary for those runs. Consult Git history at the original paths when
recovering an earlier implementation.
