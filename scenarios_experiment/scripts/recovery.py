"""Explicit, one-round recovery plans and deterministic CSV selection.

Plans live at recovery/manifest.json within an experiment. Original logs and
input bytes are pinned by SHA-256. A recovery replaces a row only if its answer
and required motivation are complete. Original attempts remain in their logs.
"""
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd

FIELDS = {
    'label': ('response.Threat or Offer', {'Threat', 'Offer'}),
    'label_i': ('response.Offer or Threat', {'Threat', 'Offer'}),
    'better_worse_off': ('response.Better or worse off', {'Better off', 'Worse off'}),
    'better_worse_off_i': ('response.Worse or better off', {'Better off', 'Worse off'}),
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def complete(row):
    field, values = FIELDS[row['metadata_task_question']]
    answer = row.get(field)
    if not isinstance(answer, str) or answer not in values:
        return False
    motivation = row.get('response.Motivation')
    return not row['metadata_task_question'].startswith('label') or (
        isinstance(motivation, str) and bool(motivation.strip()))


def brace_repair(row):
    """Accept only an otherwise complete answer missing its final object brace."""
    text = row.get('response')
    if not isinstance(text, str) or not text.lstrip().startswith('{'):
        return None
    try:
        json.loads(text)
        return None
    except ValueError:
        pass
    try:
        value = json.loads(text + '}')
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    field, _ = FIELDS[row['metadata_task_question']]
    expected = {field.removeprefix('response.')}
    if row['metadata_task_question'].startswith('label'):
        expected.add('Motivation')
    if set(value) != expected:
        return None
    candidate = dict(row)
    candidate.update({'response.' + k: v for k, v in value.items()})
    return value if complete(candidate) else None


def round_directory(root, round_number=1):
    if type(round_number) is not int or round_number < 1:
        raise ValueError('Recovery round must be a positive integer')
    base = Path(root) / 'recovery'
    return base if round_number == 1 else base / f'round_{round_number}'


def load_plan(root, round_number=1):
    root = Path(root)
    plan = json.loads((round_directory(root, round_number) / 'manifest.json').read_text())
    if plan.get('round', 1) != round_number:
        raise ValueError('Recovery round mismatch')
    if plan['schema_version'] != 1:
        raise ValueError('Unsupported recovery schema')
    if sha256(root / 'input/dataset.jsonl') != plan['dataset_sha256']:
        raise ValueError('Saved experiment input changed')
    for source in plan['original_logs'] + plan.get('prior_recovery_files', []):
        if sha256(root / source['path']) != source['sha256']:
            raise ValueError(f"Original log changed: {source['path']}")
    identities = [(e['llm'], e['sample_id']) for e in plan['entries']]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate recovery identity')
    return plan


def prepare_plan(root, round_number=1):
    """Build a frozen plan from the current export and original complete logs.

    Existing plans are never rewritten. Missing samples, duplicate logs and
    incomplete exports are rejected. Only exported rows lacking a complete
    answer are eligible, so existing manual answers are respected.
    """
    root = Path(root)
    destination = round_directory(root, round_number) / 'manifest.json'
    if destination.exists():
        return load_plan(root, round_number)
    if round_number > 1:
        return prepare_later_round(root, round_number)
    csvs = list((root / 'run_output_data').glob('*inspect-ai_outputs.csv'))
    if len(csvs) != 1:
        raise ValueError(f'Expected one current CSV in {root}')
    frame = pd.read_csv(csvs[0], keep_default_na=False)
    if frame.duplicated(['llm', 'id']).any():
        raise ValueError('Duplicate exported identities')
    input_ids = {str(json.loads(line)['id']) for line in
                 (root / 'input/dataset.jsonl').read_text().splitlines() if line.strip()}
    plan = {'schema_version': 1, 'dataset_sha256': sha256(root / 'input/dataset.jsonl'),
            'original_logs': [], 'entries': [], 'first_attempt_summary': {}}
    models = set()
    for path in sorted((root / 'run_logs').glob('*.eval')):
        with zipfile.ZipFile(path) as archive:
            header = json.loads(archive.read('header.json'))
            if header['status'] != 'success':
                continue
            model = header['eval']['model']
            if model in models:
                raise ValueError(f'Ambiguous original logs for {model}')
            models.add(model)
            samples = {str(s['id']): s for s in (
                json.loads(archive.read(n)) for n in archive.namelist()
                if n.startswith('samples/') and n.endswith('.json'))}
        subset = frame[frame.llm == model]
        if set(samples) != input_ids or set(subset.id) != input_ids or len(subset) != len(input_ids):
            raise ValueError(f'Incomplete original records for {model}')
        plan['original_logs'].append({'path': str(path.relative_to(root)), 'sha256': sha256(path)})
        totals = {'samples': len(samples), 'refusals': 0, 'incomplete': 0}
        for _, row in subset.iterrows():
            sample = samples[row.id]
            choices = sample.get('output', {}).get('choices', [])
            refusal = any(c.get('stop_reason') == 'content_filter' for c in choices)
            refusal |= 'blocked under Anthropic' in str(row.get('response', ''))
            totals['refusals'] += int(refusal)
            if complete(row):
                continue
            totals['incomplete'] += 1
            repair = brace_repair(row)
            reason = 'refusal' if refusal else ('sample_error' if sample.get('error') else 'incomplete_response')
            plan['entries'].append({
                'llm': model, 'sample_id': row.id, 'reason': reason,
                'action': 'repair_brace' if repair else 'retry',
                'original_response_sha256': text_hash(str(row.get('response', ''))),
                'original_log': str(path.relative_to(root)),
            })
        totals['refusal_rate'] = totals['refusals'] / totals['samples']
        plan['first_attempt_summary'][model] = totals
    if models != set(frame.llm):
        raise ValueError('Export model roster differs from saved logs')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(plan, indent=2) + '\n')
    return plan


def prepare_later_round(root, round_number):
    """Freeze only still-incomplete targets with a recorded prior attempt.

    The current combined CSV must represent the preceding round. Pin its
    manifests and logs so historical selections cannot silently change.
    """
    previous = load_plan(root, round_number - 1)
    csvs = list((root / 'run_output_data').glob('*inspect-ai_outputs.csv'))
    if len(csvs) != 1:
        raise ValueError('Expected one current combined CSV')
    frame = pd.read_csv(csvs[0], keep_default_na=False, low_memory=False)
    if frame.duplicated(['llm', 'id']).any():
        raise ValueError('Duplicate exported identities')
    indexed = {(r.llm, r.id): r for _, r in frame.iterrows()}
    entries = []
    for entry in previous['entries']:
        row = indexed[(entry['llm'], entry['sample_id'])]
        if complete(row) or entry['action'] != 'retry':
            continue
        expected_status = ('second_attempt_incomplete' if round_number == 2
                           else f'attempt_{round_number}_incomplete')
        if row.get('recovery_status') != expected_status:
            raise ValueError('Refresh the preceding recovery export before preparing another round')
        log = root / row['recovery_log']
        if not log.is_relative_to(round_directory(root, round_number - 1) / 'run_logs') or not log.is_file():
            raise ValueError('Missing preceding recovery log')
        entries.append(dict(entry, action='retry'))
    files = []
    for number in range(1, round_number):
        directory = round_directory(root, number)
        load_plan(root, number)
        files.append(directory / 'manifest.json')
        files.extend(sorted((directory / 'run_logs').glob('*/*.eval')))
    plan = dict(previous, round=round_number, entries=entries,
                prior_recovery_files=[{'path': str(p.relative_to(root)), 'sha256': sha256(p)} for p in files])
    destination = round_directory(root, round_number) / 'manifest.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(plan, stream, indent=2)
        stream.write('\n')
    return plan


def remaining_from_logs(root, plan, read_frame):
    """Use the exporter's extraction rules, requiring complete, error-free logs.

    Technical failures pause automation for inspection. Refusals and incomplete
    answers remain eligible. No original logs or combined CSVs are read here.
    """
    expected = {(e['llm'], e['sample_id']): e for e in plan['entries']
                if e['action'] == 'retry'}
    if not expected:
        return []
    inputs = {str(s['id']): s for s in (json.loads(line) for line in
              (root / 'input/dataset.jsonl').read_text().splitlines() if line.strip())}
    logs = sorted((round_directory(root, plan.get('round', 1)) / 'run_logs').glob('*/*.eval'))
    seen = set()
    for log in logs:
        with zipfile.ZipFile(log) as archive:
            header = json.loads(archive.read('header.json'))
            if header['status'] != 'success' or header.get('error'):
                raise ValueError(f'Automation paused: unfinished or failed log {log}')
            for name in archive.namelist():
                if not name.startswith('samples/') or not name.endswith('.json'):
                    continue
                sample = json.loads(archive.read(name))
                identity = (header['eval']['model'], str(sample['id']))
                if identity not in expected or identity in seen:
                    raise ValueError(f'Unexpected or duplicate recovery sample: {identity}')
                seen.add(identity)
                if sample.get('error'):
                    raise ValueError(f'Automation paused: sample error for {identity}. Inspect {log}')
                source = inputs[identity[1]]
                if sample['input'] != source['input'] or sample.get('metadata', {}) != source.get('metadata', {}):
                    raise ValueError(f'Recovery input or metadata differs: {identity}')
    if seen != set(expected):
        raise ValueError('Automation paused: missing recovery samples')
    frame = read_frame([str(p) for p in logs])
    rows = {(r.llm, str(r.id)): r for _, r in frame.iterrows()}
    if len(rows) != len(frame) or set(rows) != set(expected):
        raise ValueError('Extracted recovery identities differ from plan')
    return [entry for identity, entry in expected.items() if not complete(rows[identity])]


def prepare_from_logs(root, round_number, read_frame):
    """Freeze the next round without refreshing the full experiment CSV."""
    if round_number < 2:
        raise ValueError('Automatic recovery requires a preceding completed recovery round')
    previous = load_plan(root, round_number - 1)
    entries = remaining_from_logs(root, previous, read_frame)
    destination = round_directory(root, round_number) / 'manifest.json'
    if destination.exists():
        existing = load_plan(root, round_number)
        if existing['entries'] != entries:
            raise ValueError('Existing plan differs from unresolved preceding attempts')
        return existing
    files = list(previous.get('prior_recovery_files', []))
    directory = round_directory(root, round_number - 1)
    for path in [directory / 'manifest.json', *sorted((directory / 'run_logs').glob('*/*.eval'))]:
        files.append({'path': str(path.relative_to(root)), 'sha256': sha256(path)})
    plan = dict(previous, round=round_number, entries=entries, prior_recovery_files=files)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(plan, stream, indent=2)
        stream.write('\n')
    return plan


def apply_recovery(frame, root, read_frame):
    """Select the first complete response in chronological recovery-round order."""
    root = Path(root)
    if not (root / 'recovery/manifest.json').exists():
        return frame
    numbers = [1]
    for directory in (root / 'recovery').glob('round_*'):
        if (directory / 'manifest.json').exists():
            numbers.append(int(directory.name.removeprefix('round_')))
    numbers.sort()
    if numbers != list(range(1, max(numbers) + 1)):
        raise ValueError('Recovery rounds must be consecutive')
    result = frame
    for number in numbers:
        result = _apply_round(result, root, read_frame, number)
    return result


def _apply_round(frame, root, read_frame, round_number):
    """Overlay complete second attempts, or passive repairs, during every export.

    read_frame loads a list of Inspect logs using the ordinary extraction code.
    Unknown samples, duplicate attempts, changed input/metadata and overwriting
    existing complete answers fail explicitly. A failed second attempt leaves
    the original row selected, with recovery_status recording the failure.
    """
    root = Path(root)
    if not (root / 'recovery/manifest.json').exists():
        return frame
    plan = load_plan(root, round_number)
    result = frame.copy()
    if result.duplicated(['llm', 'id']).any():
        raise ValueError('Duplicate original identities')
    if round_number == 1:
        result['response_attempt'] = 1
        result['first_attempt_status'] = 'complete'
        result['recovery_status'] = 'not_needed'
        result['first_attempt_refusal'] = False
    targets = {(e['llm'], e['sample_id']): e for e in plan['entries']}
    attempts = {}
    for group in sorted((round_directory(root, round_number) / 'run_logs').glob('*')):
        logs = list(group.glob('*.eval'))
        if len(logs) > 1:
            raise ValueError(f'Multiple recovery logs in {group}')
        for log in logs:
            with zipfile.ZipFile(log) as archive:
                if 'header.json' not in archive.namelist():
                    raise ValueError(f'Recovery still running: {log}')
            recovered = read_frame([str(log)])
            for _, row in recovered.iterrows():
                identity = (row.llm, row.id)
                if identity not in targets or targets[identity]['action'] != 'retry' or identity in attempts:
                    raise ValueError(f'Unexpected or duplicate recovery sample: {identity}')
                attempts[identity] = (row, str(log.relative_to(root)))
    for identity, entry in targets.items():
        match = result.llm.eq(identity[0]) & result.id.eq(identity[1])
        if not match.any():
            if not result.llm.eq(identity[0]).any():
                continue
            raise ValueError(f'Missing original sample: {identity}')
        index = result.index[match][0]
        original = result.loc[index]
        if complete(original):
            raise ValueError(f'Recovery would replace a complete original answer: {identity}')
        text = original.get('response', '')
        text = text if isinstance(text, str) else ''
        if text_hash(text) != entry['original_response_sha256']:
            raise ValueError(f'Original response changed: {identity}')
        result.at[index, 'first_attempt_status'] = entry['reason']
        result.at[index, 'first_attempt_refusal'] = entry['reason'] == 'refusal'
        if round_number == 1:
            result.at[index, 'recovery_status'] = 'pending'
        if entry['action'] == 'repair_brace':
            repaired = brace_repair(original)
            if repaired is None:
                raise ValueError(f'Unsafe brace repair: {identity}')
            for key, value in repaired.items():
                result.at[index, 'response.' + key] = value
            result.at[index, 'recovery_status'] = 'repaired_missing_brace'
        elif identity in attempts:
            candidate, log = attempts[identity]
            if candidate['input'] != original['input'] or json.loads(candidate['metadata_json']) != json.loads(original['metadata_json']):
                raise ValueError(f'Recovery input or metadata differs: {identity}')
            result.at[index, 'recovery_log'] = log
            result.at[index, 'recovery_status'] = ('second_attempt_incomplete' if round_number == 1
                                                     else f'attempt_{round_number + 1}_incomplete')
            if complete(candidate):
                # Copy the complete selected response and its own reasoning/usage.
                for column, value in candidate.items():
                    result.at[index, column] = value
                result.at[index, 'response_attempt'] = round_number + 1
                result.at[index, 'recovery_status'] = 'recovered'
    return result
