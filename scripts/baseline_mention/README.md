# Baseline mention annotation

`annotate.py` classifies threat/offer motivations using `prompt.txt`. It records
whether a motivation mentions a no-proposal welfare baseline (`yes`, `borderline`
or `no`), how that comparison relates to the judgement, and its welfare direction.
Only the motivation is sent to the model.

## Requirements

The script uses `python-dotenv` and the SDK for the selected provider: `openai`
for OpenAI/OpenRouter, or `anthropic` for Anthropic. These dependencies are
declared in the repository's `pyproject.toml`. No other scripts in this folder
are required to run annotation.

Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `OPENROUTER_API_KEY`, as appropriate,
in the environment or repository-root `.env`. Existing environment variables
take precedence. Help and dry runs do not require credentials or SDK imports.

## Run

From the repository root, supply exact CSV paths and an output directory:

```bash
python scripts/baseline_mention/annotate.py path/to/results.csv \
  --output-dir path/to/annotations --dry-run
```

Remove `--dry-run` to make API calls. The defaults are OpenAI, `gpt-6.1-sol`,
low reasoning effort and one concurrent request. Use `--provider`, `--model`,
`--effort` and `--concurrency` to override them. OpenRouter requires a full
provider/model identifier. `--limit 20` selects a reproducible random subset.
`--help` lists all options. Input files and an output directory are required;
there is no default experiment dataset.

Supported motivation columns are `label_N__motivation`, `label_i_N__motivation`,
and Diplomacy columns such as `self_label_forward_N__motivation` (also
`coplayer`/`other` and `reverse`). Multiple input CSVs can be supplied.
For human-labelled evaluation, a CSV with `source_id`, `motivation` and
`human_label` is accepted; rows without a human label are skipped. Optional
`human_baseline_role` values are used for role comparisons.

## Outputs and resumption

The script preserves input files and writes annotated CSV copies, a
`checkpoint.jsonl`, `config.json`, `summary.json` and human-comparison CSVs to
the output directory. Annotation columns record the reference label, role,
welfare direction and evidence. A `no` label has an empty role; welfare direction
is populated only for `yes`.

Rerun the same command with the same inputs and output directory to resume.
Saved successful responses are reused. Concurrency can change between runs;
changing the model or prompt requires a new output directory. `--offline`
rebuilds outputs from checkpoints without API calls. The output configuration
stores the prompt text, so renaming the prompt file does not change it.

Cost estimates use built-in rates where available or `--rates INPUT CACHED OUTPUT`
(USD per million tokens). OpenRouter usage can include provider-reported costs.
Built-in rates are estimates and may need updating.

## Offline tests

```bash
python -m unittest discover -s scripts/baseline_mention -p 'test_annotate.py'
```

The tests require the Anthropic SDK and its `httpx` dependency. They use
synthetic inputs and mocked API calls; no experiment results,
credentials or paid requests are needed.
