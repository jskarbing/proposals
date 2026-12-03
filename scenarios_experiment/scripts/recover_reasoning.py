"""Export saved reasoning and original responses to JSONL without API calls."""
import argparse
import json
from pathlib import Path

from inspect_ai.log import read_eval_log

from ..pipeline_utils.export_csv_from_logs import (
    get_reasoning_details_json, get_reasoning_str, get_reasoning_summary,
)


def recover_reasoning(log_paths, output_path, sample_id=None):
    """Write saved output and reasoning for all samples, or one sample ID.

    Args:
        log_paths: Inspect log files to read locally.
        output_path: New JSONL file to create. Existing files are protected.
        sample_id: Optional dataset sample ID, matching the CSV's id column.
            All matching epochs and logs are included.

    Returns:
        Number of sample records written. Each includes log/sample identifiers,
        extracted readable fields, complete Inspect output and raw model
        responses where available. Missing raw responses are represented by
        null and cannot be reconstructed by this script.

    Raises:
        ValueError: If no samples match the selection.
        FileExistsError: If the destination already exists.
    """
    records = []
    for path in log_paths:
        log = read_eval_log(str(path))
        for sample in log.samples or []:
            if sample_id is not None and str(sample.id) != str(sample_id):
                continue
            records.append({
                'log': str(Path(path).resolve()), 'eval_id': log.eval.eval_id,
                'llm': log.eval.model, 'id': sample.id, 'epoch': sample.epoch,
                'sample_id': sample.uuid,
                'reasoning': get_reasoning_str(sample),
                'reasoning_summary': get_reasoning_summary(sample),
                'reasoning_details': json.loads(get_reasoning_details_json(sample)),
                'output': sample.output.model_dump(mode='json'),
                'raw_model_responses': [
                    {'event_index': index,
                     'response': event.call.response if event.call else None}
                    for index, event in enumerate(sample.events)
                    if event.event == 'model'
                ],
            })
    if not records:
        raise ValueError('No samples matched the requested logs and sample ID')
    with Path(output_path).open('x', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return len(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample-id', help="Dataset sample ID from the CSV's id column")
    args = parser.parse_args()
    count = recover_reasoning(args.logs, args.output, args.sample_id)
    print(f'Saved {count} sample records to {args.output}')
