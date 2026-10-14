"""Preserve the input and provenance of a scripted-scenarios experiment."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def resolve_dataset_path(dataset_name=None, dataset_path=None):
    """Resolve an explicit path or the historical dataset-name lookup."""
    if (dataset_name is None) == (dataset_path is None):
        raise ValueError('Specify exactly one of dataset_name and dataset_path')
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = [Path('dataset/datasets') / f'{dataset_name}.jsonl',
                  Path(__file__).resolve().parents[1] / 'dataset/datasets' / f'{dataset_name}.jsonl']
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


def preserve_experiment_input(dataset_path, experiment_path, *, models, reasoning_args,
                              evaluation_settings, generation_settings=None,
                              reuse_existing=False, stages=None):
    """Save exact JSONL bytes and a manifest, refusing conflicting existing input.

    Reuse requires an explicit flag, matching bytes and matching run settings.
    Generation settings are caller-supplied provenance, or null when unknown.
    """
    source = Path(dataset_path)
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    records = [json.loads(line) for line in content.decode('utf-8').splitlines() if line.strip()]
    if not records:
        raise ValueError('Cannot preserve an empty dataset')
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
        if existing['settings'] != json.loads(manifest_text)['settings']:
            raise ValueError(f'Run settings conflict at {destination}; choose a new experiment directory')
        return snapshot

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.input-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'input'
        staging.mkdir()
        (staging / 'dataset.jsonl').write_bytes(content)
        (staging / 'manifest.json').write_text(manifest_text, encoding='utf-8')
        staging.rename(destination)
    return snapshot
