"""Find complete successful logs without loading provider clients."""
import json
from pathlib import Path
import zipfile


def completed_model_logs(experiment_path):
    """Return one successful log per model, rejecting ambiguous successful reruns.

    Failed logs are retained on disk but excluded from the combined export.
    Sample identities and errors are checked against the saved task dataset.
    """
    root = Path(experiment_path)
    expected = {str(json.loads(line)['id']) for line in
                (root / 'input/dataset.jsonl').read_text().splitlines() if line.strip()}
    found = {}
    for path in sorted((root / 'run_logs').glob('*.eval')):
        with zipfile.ZipFile(path) as archive:
            header = json.loads(archive.read('header.json'))
            if header['status'] != 'success':
                continue
            model = header['eval']['model']
            samples = [json.loads(archive.read(n)) for n in archive.namelist()
                       if n.startswith('samples/') and n.endswith('.json')]
            if (len(samples) != len(expected) or
                    {str(s['id']) for s in samples} != expected or
                    any(s.get('error') for s in samples)):
                raise ValueError(f'Incomplete successful log: {path}')
            if model in found:
                raise ValueError(f'Multiple successful logs for {model}: select the intended run explicitly')
            found[model] = str(path)
    return found
