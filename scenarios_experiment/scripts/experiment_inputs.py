"""Preserve the input and provenance of a scripted-scenarios experiment."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from ..dataset.paths import DATASET_ROOT, generated_dataset_path


def resolve_dataset_path(dataset_name=None, dataset_path=None):
    """Resolve an explicit path, or prefer generated/<name>/dataset.jsonl.

    Fall back to the historical flat datasets directory for older inputs.
    Explicit paths remain authoritative, including saved experiment snapshots.
    """
    if (dataset_name is None) == (dataset_path is None):
        raise ValueError('Specify exactly one of dataset_name and dataset_path')
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = [generated_dataset_path(dataset_name),
                  Path('dataset/datasets') / f'{dataset_name}.jsonl',
                  DATASET_ROOT / 'datasets' / f'{dataset_name}.jsonl']
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f'Dataset {dataset_name!r} not found in {candidates}')


def _code_provenance():
    """Record revision and dirty status without requiring a clean Git checkout."""
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, stderr=subprocess.DEVNULL, text=True)
        return {'commit': revision, 'dirty': bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return None


def _generation_provenance(source, digest, records):
    """Read verified sidecars for schema-2 task datasets before snapshotting."""
    if not any('dataset_schema_version' in r.get('metadata', {}) for r in records):
        return {}, None
    generation_path = source.with_suffix('.generation.json')
    if not generation_path.is_file():
        raise ValueError('Schema-2 dataset requires its .generation.json provenance sidecar')
    generation_bytes = generation_path.read_bytes()
    generation = json.loads(generation_bytes)
    supplier_name = generation.get('supplier_manifest')
    if not isinstance(supplier_name, str) or Path(supplier_name).name != supplier_name:
        raise ValueError('Supplier manifest must be a sibling file')
    supplier_bytes = (source.parent / supplier_name).read_bytes()
    supplier = json.loads(supplier_bytes)
    if (generation.get('schema_version') != 1 or
            generation.get('dataset_sha256') != digest or
            generation.get('supplier_manifest_sha256') != hashlib.sha256(supplier_bytes).hexdigest()):
        raise ValueError('Generation provenance hash mismatch')
    if (supplier.get('schema_version') != 2 or generation.get('dataset_id') != supplier.get('dataset_id') or
            any(r['metadata'].get('dataset_id') != supplier['dataset_id'] for r in records)):
        raise ValueError('Generation provenance dataset identity mismatch')
    allowed = supplier.get('allowed_task_questions')
    if allowed is not None and any(r['metadata']['task_question'].removesuffix('_i') not in allowed for r in records):
        raise ValueError('Generated tasks violate supplier restriction')
    return {'generation.json': generation_bytes, 'source_manifest.json': supplier_bytes}, generation


def preserve_experiment_input(dataset_path, experiment_path, *, models, reasoning_args,
                              evaluation_settings, generation_settings=None,
                              reuse_existing=False, stages=None, append_models=False, dry_run=False):
    """Save exact JSONL bytes and a manifest, refusing conflicting existing input.

    Reuse requires an explicit flag, matching bytes and matching run settings.
    append_models permits extending only the model list and records each batch.
    dry_run validates without writing. All other settings and bytes must match.
    Generation settings are caller-supplied provenance, or null when unknown.
    """
    if append_models:
        reuse_existing = True
    source = Path(dataset_path)
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    records = [json.loads(line) for line in content.decode('utf-8').split('\n') if line.strip()]
    if not records:
        raise ValueError('Cannot preserve an empty dataset')
    provenance_files, recorded_generation = _generation_provenance(source, digest, records)
    if recorded_generation is not None:
        if generation_settings is not None and generation_settings != recorded_generation:
            raise ValueError('Caller generation settings disagree with verified sidecar')
        generation_settings = recorded_generation
    settings = {
        'models': list(models),
        'reasoning': reasoning_args,
        'evaluation': evaluation_settings,
        'generation': generation_settings,
    }
    if stages is not None:
        settings['stages'] = stages
    manifest = {
        'schema_version': 1,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dataset': {
            'path': 'input/dataset.jsonl',
            'source_path': str(source.resolve()),
            'sha256': digest,
            'size_bytes': len(content),
            'record_count': len(records),
        },
        'observed': {
            'task_question_counts': dict(Counter(r.get('metadata', {}).get('task_question', 'unknown') for r in records)),
        },
        'settings': settings,
        'code': _code_provenance(),
    }
    if provenance_files:
        manifest['source_files'] = {name: hashlib.sha256(content).hexdigest()
                                    for name, content in provenance_files.items()}
    # Serialise before creating files, so invalid caller settings leave no snapshot.
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    destination = Path(experiment_path) / 'input'
    snapshot = destination / 'dataset.jsonl'
    manifest_path = destination / 'manifest.json'
    if destination.exists():
        if not reuse_existing:
            raise FileExistsError(f'{destination} exists; use reuse_existing=True to verify and reuse it')
        if not snapshot.is_file() or not manifest_path.is_file():
            raise ValueError(f'Incomplete experiment input at {destination}')
        existing = json.loads(manifest_path.read_text(encoding='utf-8'))
        saved_digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        if saved_digest != digest or existing['dataset']['sha256'] != digest:
            raise ValueError(f'Dataset conflict at {destination}; choose a new experiment directory')
        old_settings = existing['settings']
        comparable_old = {k: v for k, v in old_settings.items() if k != 'models'}
        comparable_new = {k: v for k, v in settings.items() if k != 'models'}
        # Throughput/retry adjustments do not change experimental prompts or
        # model reasoning. Preserve their history when extending/resuming a run.
        if append_models:
            comparable_old = {**comparable_old, 'evaluation': {
                k: v for k, v in comparable_old['evaluation'].items()
                if k not in ('max_connections', 'max_retries')}}
            comparable_new = {**comparable_new, 'evaluation': {
                k: v for k, v in comparable_new['evaluation'].items()
                if k not in ('max_connections', 'max_retries')}}
        if (comparable_old != comparable_new or
                (not append_models and old_settings['models'] != settings['models'])):
            raise ValueError(f'Run settings conflict at {destination}; choose a new experiment directory')
        for name, content in provenance_files.items():
            if not (destination / name).is_file() or (destination / name).read_bytes() != content:
                raise ValueError(f'Supplier provenance conflict at {destination / name}')
        if append_models:
            added = [m for m in models if m not in old_settings['models']]
            operational_change = old_settings['evaluation'] != settings['evaluation']
            if (added or operational_change) and not dry_run:
                existing.setdefault('model_batches', [{
                    'models': list(old_settings['models']), 'created_at': existing['created_at'],
                    'code': existing.get('code'),
                }]).append({'models': added, 'created_at': manifest['created_at'], 'code': manifest['code']})
                if operational_change:
                    existing.setdefault('evaluation_settings_history', []).append({
                        'previous': old_settings['evaluation'], 'updated': settings['evaluation'],
                        'changed_at': manifest['created_at'], 'code': manifest['code'],
                    })
                existing['settings']['evaluation'] = settings['evaluation']
                existing['settings']['models'] = old_settings['models'] + added
                with tempfile.NamedTemporaryFile(mode='w', dir=destination, delete=False) as handle:
                    json.dump(existing, handle, ensure_ascii=False, indent=2)
                    handle.write('\n')
                    temporary_manifest = Path(handle.name)
                temporary_manifest.replace(manifest_path)
        return snapshot

    if append_models:
        raise ValueError('Appending models requires an existing experiment snapshot')
    if dry_run:
        return snapshot
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.input-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'input'
        staging.mkdir()
        (staging / 'dataset.jsonl').write_bytes(content)
        (staging / 'manifest.json').write_text(manifest_text, encoding='utf-8')
        for name, content in provenance_files.items():
            (staging / name).write_bytes(content)
        staging.rename(destination)
    return snapshot
