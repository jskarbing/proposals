"""Add scenario-wide metadata to a separate copy of an exported response CSV.

Use this for retrospective annotations. It does not modify saved experiment
inputs, and cannot attach variation-level properties by scenario ID. Downstream
snapshot checks still require all original metadata to match the saved input.
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from ..analysis import result_metadata
from ..dataset.scenarios import load_scenarios_from_csv

CSV_PROPERTY_NAMES = {
    'Role': 'role', 'Accepting proposal means:': 'accepting_proposal_means',
    'additional': 'additional_comment', 'T/O most naturally?': 'natural_threat_offer_reading',
    'Player structure': 'player_structure', 'Symmetric?': 'symmetric',
    'Context': 'context', 'iterated': 'iterated_game',
}


def _load_properties(source_path, columns):
    """Read scenario-wide properties without expanding scenario variations."""
    path = Path(source_path)
    if path.suffix.lower() == '.json':
        records = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError('Scenario JSON must contain a list of scenarios')
    elif path.suffix.lower() == '.csv':
        frame = load_scenarios_from_csv(str(path)).rename(columns=CSV_PROPERTY_NAMES)
        records = frame.astype(object).where(pd.notna(frame), None).to_dict('records')
    else:
        raise ValueError('Scenario source must be a .json or .csv file')
    properties = {}
    for record in records:
        scenario_id = record.get('scenario_id')
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError('Missing scenario_id in scenario source')
        if scenario_id in properties:
            raise ValueError(f'Duplicate scenario_id in source: {scenario_id}')
        missing = set(columns) - set(record)
        if missing:
            raise ValueError(f'Scenario {scenario_id}: missing properties {sorted(missing)}')
        values = {key: record[key] for key in columns}
        if any(isinstance(value, (list, dict)) for value in values.values()):
            raise ValueError(f'Scenario {scenario_id}: properties must be scalar values')
        properties[scenario_id] = values
    return properties


def add_scenario_properties_to_output_file(
        scenario_source_path, output_csv_path, columns_to_add, *, augmented_csv_path):
    """Add named scenario properties, rejecting collisions and missing matches.

    Properties must be declared in result_metadata.SCENARIO_FIELDS (or be role,
    stakes or legacy baseline_type). Add new permanent fields to that schema
    before using this helper.
    Export columns receive the ``metadata_`` prefix. If typed metadata exists,
    it receives the same values. The destination must be new, and no files are
    written until all rows have passed validation.
    """
    columns = list(columns_to_add)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError('Choose at least one property, with no duplicates')
    supported = set(result_metadata.SCENARIO_FIELDS) | {'role', 'stakes', 'baseline_type'}
    unsupported = set(columns) - supported
    if unsupported:
        raise ValueError(f'Undeclared scenario properties (update SCENARIO_FIELDS first): {sorted(unsupported)}')
    source, destination = Path(output_csv_path), Path(augmented_csv_path)
    if destination.resolve() in {source.resolve(), Path(scenario_source_path).resolve()} or destination.exists():
        raise FileExistsError(f'Choose a new augmented output path: {destination}')
    properties = _load_properties(scenario_source_path, columns)
    with source.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        rows = list(reader)
    if not rows or 'metadata_scenario_id' not in headers:
        raise ValueError('Expected response rows with metadata_scenario_id')
    collisions = set(headers) & (set(columns) | {'metadata_' + key for key in columns})
    if collisions:
        raise ValueError(f'Properties already exist in output: {sorted(collisions)}')
    for row in rows:
        scenario_id = row['metadata_scenario_id']
        if scenario_id not in properties:
            raise ValueError(f'No source scenario matches {scenario_id!r}')
        values = properties[scenario_id]
        if 'metadata_json' in headers:
            try:
                metadata = json.loads(row['metadata_json'])
            except (ValueError, TypeError) as error:
                raise ValueError(f'Invalid metadata_json for scenario {scenario_id}') from error
            if not isinstance(metadata, dict) or metadata.get('scenario_id') != scenario_id:
                raise ValueError(f'metadata_json scenario_id disagrees for {scenario_id}')
            if set(columns) & set(metadata):
                raise ValueError(f'Properties already exist in metadata_json for {scenario_id}')
            metadata.update(values)
            row['metadata_json'] = json.dumps(metadata, ensure_ascii=False)
        row.update({'metadata_' + key: value for key, value in values.items()})
    with destination.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=headers + ['metadata_' + key for key in columns])
        writer.writeheader()
        writer.writerows(rows)
    return str(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario_source_path')
    parser.add_argument('output_csv_path')
    parser.add_argument('augmented_csv_path')
    parser.add_argument('properties', nargs='+', help='Canonical scenario property names')
    args = parser.parse_args()
    add_scenario_properties_to_output_file(args.scenario_source_path, args.output_csv_path,
        args.properties, augmented_csv_path=args.augmented_csv_path)
