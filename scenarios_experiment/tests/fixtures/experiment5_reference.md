# Experiment 5 preparation reference

`experiment5_responses.csv` contains the first model and first two scenarios from
`experiments/5_minimal_20260505/run_output_data/260505_16-50-04_inspect-ai_outputs.csv`.
Only identifiers, sample metadata and the four answer columns are included.

`experiment5_expected.json` contains their prepared rows captured before pipeline
batch two changed data loading and aggregation. Null outcomes represent tasks
that were not asked. Tests compare existing values and allow additive metadata.
The full archived export was also compared manually against its pre-change
preparation: all 864 model–situation rows and existing columns matched exactly.
