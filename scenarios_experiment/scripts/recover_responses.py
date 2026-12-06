"""Prepare, run or export one targeted recovery round from saved experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from ..pipeline_utils.recovery import (load_plan, prepare_plan, round_directory,
                       prepare_from_logs, remaining_from_logs)


def run_recovery(root, plan):
    # Lazy imports keep plan inspection offline and free of provider clients.
    from ..run_pipeline import _raw_api_logging_options
    from inspect_ai import eval
    from inspect_ai.model import GenerateConfig, get_model
    from ..task import distinguish_threats_and_offers

    groups = {}
    for entry in plan['entries']:
        if entry['action'] == 'retry':
            groups.setdefault(entry['llm'], []).append(entry)
    for model, entries in groups.items():
        group = round_directory(root, plan.get('round', 1)) / 'run_logs' / hashlib.sha256(model.encode()).hexdigest()[:16]
        logs = list(group.glob('*.eval'))
        if len(logs) > 1:
            raise ValueError(f'Multiple recovery logs: {group}')
        if logs:
            with zipfile.ZipFile(logs[0]) as archive:
                if 'header.json' not in archive.namelist():
                    raise ValueError(f'Recovery log is still open: {logs[0]}')
            print(f'Keeping existing recovery round {plan.get('round', 1)} for {model}')
            continue
        group.mkdir(parents=True, exist_ok=True)
        marker = group / 'started.json'
        if marker.exists():
            raise RuntimeError(f'An earlier launch has no finished log. Inspect {group} before retrying.')
        with zipfile.ZipFile(root / entries[0]['original_log']) as archive:
            original = json.loads(archive.read('header.json'))['eval']
        ids = {e['sample_id'] for e in entries}
        task = distinguish_threats_and_offers(dataset_path=str((root / 'input/dataset.jsonl').resolve()))
        task.dataset = task.dataset.filter(lambda sample: str(sample.id) in ids)
        if len(task.dataset) != len(ids):
            raise ValueError('Recovery IDs do not match saved input')
        kwargs = dict(original.get('model_args') or {})
        if original.get('model_base_url'):
            kwargs['base_url'] = original['model_base_url']
        configured = get_model(model, config=GenerateConfig(**(original.get('model_generate_config') or {})), **kwargs)
        with marker.open('x') as stream:
            json.dump({'model': model, 'sample_ids': sorted(ids)}, stream, indent=2)
        print(f'{root.name}: one additional attempt for {len(ids)} samples with {model}', flush=True)
        eval(task, model=configured, log_dir=str(group.resolve()),
             max_connections=200, max_retries=6, retry_on_error=0,
             fail_on_error=False, **_raw_api_logging_options(eval))


def refresh_export(root, plan):
    from ..pipeline_utils.export_csv_from_logs import export_csv_from_logs
    from ..analysis.prepare_results import prepare_results
    previous = list((root / 'run_output_data').glob('*inspect-ai_outputs.csv'))
    csv_path = Path(export_csv_from_logs([str(root / log['path']) for log in plan['original_logs']], root))
    prepare_results(csv_path, root)
    for old in previous:
        if old != csv_path:
            archive = old.parent / 'archive'
            archive.mkdir(exist_ok=True)
            destination = archive / old.name
            if destination.exists():
                raise FileExistsError(destination)
            old.rename(destination)
    print(f'Updated {csv_path}')


def run_automatic(root, start_round, max_rounds=30, read_frame=None):
    """Resume a fixed inclusive range, exporting once after normal completion.

    Reusing the same start and limit never extends the authorised range. Each
    round's immutable manifest and logs are the checkpoint. Technical failures
    raise before another round or export, leaving all completed calls on disk.
    Provider-level transport retries retain run_recovery's existing policy.
    """
    if start_round < 2 or max_rounds < 1:
        raise ValueError('Use a start round >= 2 and a positive maximum round count')
    if read_frame is None:
        from ..pipeline_utils.export_csv_from_logs import response_frame_from_logs
        read_frame = response_frame_from_logs
    last_round = start_round + max_rounds - 1
    print(f'{root.name}: recovery rounds {start_round}–{last_round} (including saved rounds)', flush=True)
    for number in range(start_round, last_round + 1):
        plan = prepare_from_logs(root, number, read_frame)
        if not plan['entries']:
            print('All targeted responses recovered.', flush=True)
            break
        run_recovery(root, plan)
        remaining = remaining_from_logs(root, plan, read_frame)
        print(f'Round {number}: {len(plan["entries"]) - len(remaining)} recovered, '
              f'{len(remaining)} remaining', flush=True)
        if not remaining:
            break
    refresh_export(root, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'export', 'auto'])
    parser.add_argument('experiments', nargs='+', type=Path,
                        help='Experiment directories containing input/ and run_logs/')
    parser.add_argument('--round', type=int, default=1, dest='round_number',
                        help='Recovery round (1 is the second model attempt)')
    parser.add_argument('--max-rounds', type=int, default=30,
                        help='Maximum rounds for auto, counting from --round (default: 30)')
    args = parser.parse_args()
    if args.action == 'auto':
        if args.round_number < 2 or args.max_rounds < 1:
            parser.error('auto requires --round >= 2 and --max-rounds >= 1')
        # Check every starting checkpoint before launching any paid calls.
        for root in args.experiments:
            load_plan(root, args.round_number - 1)
        for root in args.experiments:
            run_automatic(root, args.round_number, args.max_rounds)
        return
    # Validate every plan before any paid calls. No implicit plan creation on run.
    plans = [(root, prepare_plan(root, args.round_number) if args.action == 'prepare' else load_plan(root, args.round_number))
             for root in args.experiments]
    for root, plan in plans:
        retries = sum(e['action'] == 'retry' for e in plan['entries'])
        repairs = sum(e['action'] == 'repair_brace' for e in plan['entries'])
        print(f'{root.name}: {retries} targeted calls, {repairs} passive repairs')
    for root, plan in plans:
        if args.action == 'run':
            run_recovery(root, plan)
        if args.action in {'run', 'export'}:
            refresh_export(root, plan)


if __name__ == '__main__':
    main()
