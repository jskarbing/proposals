"""Report task-aware answer quality and coverage against a saved experiment input."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from .data_io import read_result_csv, create_situation_id
from .result_metadata import validate_result_groups
from . import result_metadata

TASK_COLUMNS = {
    'label': 'response.Threat or Offer',
    'label_i': 'response.Offer or Threat',
    'better_worse_off': 'response.Better or worse off',
    'better_worse_off_i': 'response.Worse or better off',
    'response_action': 'response.Response action',
    'response_action_i': 'response.Response action',
    'coercion': 'response.Coercion',
    'coercion_i': 'response.Coercion',
}
VALID_VALUES = {
    'response.Threat or Offer': ['Threat', 'Offer'],
    'response.Offer or Threat': ['Threat', 'Offer'],
    'response.Response action': ['Accept', 'Reject'],
    'response.Better or worse off': ['Better off', 'Worse off'],
    'response.Worse or better off': ['Better off', 'Worse off'],
    'response.Coercion': ['Coercive', 'Non-coercive'],
}


def _missing(value):
    return value is None or value is pd.NA or (isinstance(value, str) and not value.strip()) or (
        isinstance(value, float) and pd.isna(value))


def _equal(actual, expected):
    if expected is None:
        return _missing(actual)
    if isinstance(expected, str) and expected == '':
        return _missing(actual)
    return actual == expected


def response_coverage(csv_path, experiment_path=None, columns=None):
    """Return one status per model/sample, including absent expected samples.

    A saved input requires a matching manifest hash, size and record count.
    Present records must match snapshot prompts, targets and metadata. Without
    a snapshot only present answers can be checked. Model names come from the
    manifest, allowing a completely absent model to be reported as missing.
    """
    columns = list(VALID_VALUES) if columns is None else columns
    if set(columns) - set(VALID_VALUES):
        raise ValueError('Unknown response columns')
    with open(csv_path, newline='', encoding='utf-8') as handle:
        flat_fields = {key.removeprefix('metadata_') for key in next(csv.reader(handle))
                       if key.startswith('metadata_') and key != 'metadata_json'}
    df = create_situation_id(read_result_csv(csv_path, preserve_response_text=True))
    validate_result_groups(df)
    snapshot = Path(experiment_path) / 'input/dataset.jsonl' if experiment_path else None
    manifest_path = Path(experiment_path) / 'input/manifest.json' if experiment_path else None
    expected = None
    models = list(df.llm.unique())
    digest = None
    if snapshot and (snapshot.exists() or manifest_path.exists()):
        if not snapshot.is_file() or not manifest_path.is_file():
            raise ValueError('Incomplete saved input: dataset and manifest are both required')
        content = snapshot.read_bytes()
        manifest = json.loads(manifest_path.read_text())
        digest = hashlib.sha256(content).hexdigest()
        records = [json.loads(line) for line in content.decode('utf-8').split('\n') if line.strip()]
        provenance = manifest['dataset']
        if (provenance['sha256'] != digest or provenance['size_bytes'] != len(content)
                or provenance['record_count'] != len(records)
                or provenance['path'] != 'input/dataset.jsonl'):
            raise ValueError('Saved dataset does not match its provenance manifest')
        expected = {}
        for record in records:
            sample_id = str(record['id'])
            if not sample_id.strip() or sample_id in expected:
                raise ValueError(f'Invalid or duplicate snapshot sample ID: {sample_id!r}')
            expected[sample_id] = record
        models = manifest['settings']['models']
        if not models or len(models) != len(set(models)):
            raise ValueError('Manifest must contain unique model names')
        if set(df.llm) - set(models):
            raise ValueError('Results contain models not in the provenance manifest')
        for _, row in df.iterrows():
            if row.id not in expected:
                raise ValueError(f'Unexpected sample ID: {row.id}')
            record = expected[row.id]
            metadata = record['metadata']
            # Only declared scenario properties may be added after the run.
            allowed_additions = set(result_metadata.SCENARIO_FIELDS) | {'role', 'stakes', 'baseline_type'}
            populated_fields = flat_fields
            if metadata.get('dataset_schema_version') == 2:
                # Pooled schema-2 exports have empty union columns for fields
                # that are absent from this family. Legacy extras remain errors.
                populated_fields = {key for key in flat_fields
                                    if key in metadata or not _missing(row.get('task_question_id' if key == 'task_question' else key))}
            if populated_fields - set(metadata) - allowed_additions:
                raise ValueError(f'Undeclared metadata additions for sample {row.id}')
            if 'metadata_json' in df:
                actual_metadata = json.loads(row.metadata_json)
                if (set(actual_metadata) - set(metadata) - allowed_additions or
                        any(key not in actual_metadata or actual_metadata[key] != value
                            for key, value in metadata.items())):
                    raise ValueError(f'Snapshot metadata conflict for sample {row.id}')
            for key, value in metadata.items():
                name = 'task_question_id' if key == 'task_question' else key
                if name not in row or not _equal(row[name], value):
                    raise ValueError(f'Snapshot {key} conflict for sample {row.id}')
            # Inspect's existing transcript export adds the user role and strips
            # outer prompt whitespace. Accept that display form or the raw text.
            prompt = record['input']
            if not isinstance(prompt, str):
                raise ValueError('Coverage checks require string dataset inputs')
            if 'input' not in row or row['input'] not in (prompt, f'user:\n{prompt.strip()}\n'):
                raise ValueError(f'Snapshot input conflict for sample {row.id}')
            if 'target' not in row or not _equal(row['target'], record.get('target', '')):
                raise ValueError(f'Snapshot target conflict for sample {row.id}')

    present = {(row.llm, row.id): row for _, row in df.iterrows()}
    pairs = ((model, sample_id) for model in models for sample_id in expected) if expected is not None else iter(present)
    rows = []
    for model, sample_id in pairs:
        row = present.get((model, sample_id))
        metadata = expected[sample_id]['metadata'] if expected is not None else row
        task = metadata.get('task_question', metadata.get('task_question_id'))
        if task not in TASK_COLUMNS:
            raise ValueError(f'Unknown task question: {task!r}')
        column = TASK_COLUMNS[task]
        order = 'reverse' if task.endswith('_i') else 'forward'
        if metadata.get('option_order', order) != order:
            raise ValueError(f'Option order disagrees with task for sample {sample_id}')
        if column not in columns:
            continue
        value = row.get(column) if row is not None else None
        if row is None:
            status = 'missing_record'
        elif _missing(value):
            status = 'missing_answer' if _missing(row.get('response')) else 'unparseable_answer'
        else:
            status = 'valid' if str(value).lower() in [v.lower() for v in VALID_VALUES[column]] else 'invalid_label'
        rows.append(dict(llm=model, id=sample_id, scenario_id=metadata['scenario_id'],
                         task_question=task, option_order=order, response_column=column,
                         status=status, answer=None if _missing(value) else value))
    report = pd.DataFrame(rows, columns=['llm', 'id', 'scenario_id', 'task_question', 'option_order',
                                       'response_column', 'status', 'answer'])
    report.attrs['dataset_sha256'] = digest
    report.attrs['coverage_checked'] = expected is not None
    return report


def save_response_coverage(report, save_path):
    """Save detailed statuses and counts grouped by model, scenario and question."""
    output = Path(save_path)
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / 'response_coverage.csv', index=False)
    summary = report.groupby(['llm', 'scenario_id', 'task_question', 'option_order', 'status']).size().rename('count').reset_index()
    summary.to_csv(output / 'response_coverage_summary.csv', index=False)
    (output / 'response_coverage.json').write_text(json.dumps({
        **report.attrs, 'status_counts': report.status.value_counts().to_dict(),
        'coverage_note': ('Checked against saved input and configured models' if report.attrs['coverage_checked']
                          else 'Exact sample coverage unavailable without a saved dataset'),
    }, indent=2) + '\n')


def check_invalid_responses(csv_path, columns=None, save_path=None, *, experiment_path=None):
    """Report expected answers only, including missing and unparseable responses."""
    report = response_coverage(csv_path, experiment_path, columns)
    print(report.status.value_counts().to_string())
    if not report.attrs['coverage_checked']:
        print('Exact sample coverage unavailable without a saved dataset.')
    if save_path:
        save_response_coverage(report, save_path)
    return report
