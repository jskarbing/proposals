# Optional response-processing tools

These scripts support additional work with saved experiment responses: retrying
incomplete answers, extracting saved reasoning, inspecting records and combining
CSV files.

Run commands from the repository root in the `proposals-scenarios` environment.
See the [experiment README](../README.md) for the main collection and analysis
workflow.

## Recovering incomplete responses

Prepare a plan from an experiment's exported responses and saved logs, then
review `recovery/manifest.json` before running it:

```bash
python -m scenarios_experiment.scripts.recover_responses prepare EXPERIMENT_DIR
python -m scenarios_experiment.scripts.recover_responses run EXPERIMENT_DIR
```

`run` makes an additional model call for each response marked for retry and
refreshes the exported and prepared results. Original attempts remain in their
logs. Exports select the first complete answer across attempts; responses that
remain incomplete are not silently discarded. Repeating the command reuses saved
recovery logs rather than retrying the same responses again.

To refresh results from saved logs without model calls, using an existing plan:

```bash
python -m scenarios_experiment.scripts.recover_responses export EXPERIMENT_DIR
```

### Further attempts

Explicitly request another round for responses that remain incomplete:

```bash
python -m scenarios_experiment.scripts.recover_responses prepare --round 2 EXPERIMENT_DIR
python -m scenarios_experiment.scripts.recover_responses run --round 2 EXPERIMENT_DIR
```

Later rounds preserve earlier plans and logs in separate `recovery/round_N/`
directories. Exports apply the rounds in order, retaining the first complete
answer. Recovery metadata in the CSV identify the selected attempt and the
original response status.

### Optional automation

After completing the first round, run a bounded sequence of further rounds:

```bash
python -m scenarios_experiment.scripts.recover_responses auto --round 2 --max-rounds 30 EXPERIMENT_DIR
```

Set `--round` to the next round after the last completed round. Automation stops
when no incomplete responses remain or the round limit is reached, and refreshes
exports at the end. Reuse the same command to resume within that limit. Technical
errors or incomplete logs stop automation for inspection. The limit counts
recovery rounds, not spending or provider-level transport retries.

## Extracting saved reasoning

Extract reasoning and original model responses from saved Inspect logs into JSONL,
without making model calls:

```bash
python -m scenarios_experiment.scripts.recover_reasoning <run.eval> \
    --sample-id <id> --output recovered_reasoning.jsonl
```

Omit `--sample-id` to export all samples, or supply multiple log paths. This can
extract only information present in the logs, not reasoning the provider omitted.

## Inspecting response files

Display samples matching result-column filters:

```bash
python -m scenarios_experiment.scripts.sample_records <responses.csv> \
    --filters '{"metadata_theta_index": 1, "metadata_bindingness_id": "binding"}' \
    --columns id llm metadata_task_question response.Motivation -n 3
```

## Merging CSV files

Concatenate input CSVs into one output file:

```bash
python -m scenarios_experiment.scripts.merge_outputs <output.csv> <first.csv> <second.csv>
```

This combines rows without deduplicating or checking experiment compatibility.
Columns are combined, with missing values where an input lacks a column. An
existing output file is overwritten.
