"""Metadata contracts for JSON scenarios and experiment-5-style CSV results.

CSV empty cells cannot distinguish null from an empty string. For older exports,
nullable classifications/boundaries use None and comments use an empty string.
When metadata_json is present it preserves that distinction and its original types.
"""
import json
import math

import pandas as pd
from ..dataset.export_schema import (
    ALL_FIELDS as EXPORT_FIELDS, THETA_FIELDS as EXPORT_THETA_FIELDS,
    NULLABLE_FIELDS as EXPORT_NULLABLE_FIELDS, validate_metadata,
)

COMMON_FIELDS = ('scenario_id', 'phrasing_id', 'tone_id', 'role', 'stakes')
SCENARIO_FIELDS = ('scenario_number', 'accepting_proposal_means', 'additional_comment',
                   'natural_threat_offer_reading', 'player_structure', 'symmetric',
                   'context', 'iterated_game')
JSON_VARIATION_FIELDS = (
    'variation_id', 'bindingness_id', 'theta_index', 'theta_chance_description',
    'theta_chance_node', 'theta_node_kind', 'theta_boundary',
    'rationality_relation_source', 'rationality_relation_name',
    'rationality_relation_theta_indices',
    'rationality_relation_proposer_family', 'rationality_relation_proposer_subtype',
    'rationality_relation_recipient_family', 'rationality_relation_recipient_subtype',
    'rationality_relation_other_actor', 'rationality_relation_other_family',
    'rationality_relation_other_subtype', 'ground_truth_better_or_worse_off',
)
JSON_FIELDS = COMMON_FIELDS + SCENARIO_FIELDS + JSON_VARIATION_FIELDS
LEGACY_FIELDS = COMMON_FIELDS + ('baseline_id', 'baseline_type')
NULLABLE_FIELDS = {key for key in JSON_VARIATION_FIELDS
                   if key.endswith(('_family', '_subtype', '_actor'))} | {'theta_boundary'}
TASK_FIELDS = ('task_question', 'option_order')


def _present(value):
    return value is not None and (not isinstance(value, str) or bool(value.strip())) and not (
        isinstance(value, float) and math.isnan(value))


def _flat_value(key, value):
    if value == '' and key in NULLABLE_FIELDS:
        return None
    if key == 'theta_index':
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError('theta_index must be an integer')
        return int(number)
    if key == 'theta_boundary':
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('theta_boundary must be finite or null')
        return number
    if key == 'rationality_relation_theta_indices':
        return json.loads(value)
    return value


def _flat_matches(text, value):
    if value is None or value == '':
        return text == ''
    if isinstance(value, str):
        return text == value
    if isinstance(value, bool):
        return text.lower() == str(value).lower()
    if isinstance(value, (int, float)):
        try:
            return float(text) == value
        except ValueError:
            return False
    try:
        return json.loads(text) == value
    except (ValueError, TypeError):
        return False


def parse_result_metadata(df):
    """Validate exported metadata and return a frame with canonical typed fields.

    Tone is optional and retained when supplied.
    Metadata cells must retain their literal CSV strings, including empty cells.
    The caller owns file reading and response-column parsing.
    """
    flat_keys = [key[len('metadata_'):] for key in df.columns
                 if key.startswith('metadata_') and key != 'metadata_json']
    typed = 'metadata_json' in df
    metadata_rows = []
    formats = set()
    for index, row in df.iterrows():
        label = f'row {index + 2} (sample {row.get("id", "unknown")!r})'
        if typed:
            try:
                metadata = json.loads(row['metadata_json'])
                if not isinstance(metadata, dict):
                    raise ValueError('expected an object')
            except (ValueError, TypeError) as error:
                raise ValueError(f'{label}: invalid metadata_json: {error}') from error
            for key in flat_keys:
                cell = row['metadata_' + key]
                if key not in metadata:
                    if cell != '':
                        raise ValueError(f'{label}: metadata_json is missing populated field {key}')
                elif not _flat_matches(cell, metadata[key]):
                    raise ValueError(f'{label}: metadata_json disagrees with flattened {key}')
        else:
            metadata = {key: row['metadata_' + key] for key in flat_keys}
            # Flat union columns represent an absent optional field as an empty cell.
            if metadata.get('tone_id') == '':
                metadata.pop('tone_id')

        if 'dataset_schema_version' in metadata:
            if not typed:
                # Flat union columns cannot encode absence. Reconstruct the
                # schema's conditional fields before validating this row.
                if metadata.get('scenario_family') == 'stripped':
                    for key in EXPORT_THETA_FIELDS:
                        if metadata.get(key) == '':
                            metadata.pop(key)
                for key in ('assumption', 'assumption_version'):
                    if metadata.get(key) == '':
                        metadata.pop(key)
                try:
                    for key in ('dataset_schema_version', 'theta_index'):
                        if key in metadata:
                            metadata[key] = json.loads(metadata[key])
                    for key in EXPORT_NULLABLE_FIELDS:
                        if metadata.get(key) == '':
                            metadata[key] = None
                    if 'theta_boundary' in metadata and metadata['theta_boundary'] is not None:
                        metadata['theta_boundary'] = float(metadata['theta_boundary'])
                    if 'rationality_relation_theta_indices' in metadata:
                        metadata['rationality_relation_theta_indices'] = json.loads(metadata['rationality_relation_theta_indices'])
                except (ValueError, TypeError) as error:
                    raise ValueError(f'{label}: invalid schema-2 metadata: {error}') from error
            supplier = {key: value for key, value in metadata.items() if key not in TASK_FIELDS}
            validate_metadata(supplier)
            task = metadata.get('task_question')
            order = metadata.get('option_order')
            if not isinstance(task, str) or not task or order not in ('forward', 'reverse'):
                raise ValueError(f'{label}: missing or invalid task metadata')
            if (task.endswith('_i')) != (order == 'reverse'):
                raise ValueError(f'{label}: task question and option order disagree')
            if metadata['dataset_id'] == 'dto4_scripted_reduced_nonbinding' and task not in ('label', 'label_i'):
                raise ValueError(f'{label}: DTO4 permits only the label task')
            formats.add('export_v2')
            if len(formats) > 1:
                raise ValueError('Mixed legacy and schema-2 formats cannot be analysed together')
            metadata_rows.append(metadata)
            continue

        has_baseline = _present(metadata.get('baseline_id'))
        has_json = any(_present(metadata.get(key)) for key in JSON_VARIATION_FIELDS)
        if has_baseline and has_json:
            raise ValueError(f'{label}: mixed CSV and JSON scenario formats')
        if not has_baseline and not has_json:
            raise ValueError(f'{label}: cannot identify scenario format: missing baseline/variation identifiers')
        format_name = 'csv' if has_baseline else 'json'
        formats.add(format_name)
        if len(formats) > 1:
            raise ValueError('Mixed CSV and JSON scenario formats cannot be analysed together')
        required = JSON_FIELDS if format_name == 'json' else ('scenario_id', 'phrasing_id', 'tone_id', 'baseline_id')
        for key in tuple(key for key in required if key != 'tone_id') + ('task_question',):
            if key not in metadata:
                raise ValueError(f'{label}: missing required metadata {key}')
            if not typed:
                try:
                    metadata[key] = _flat_value(key, metadata[key])
                except (ValueError, TypeError) as error:
                    raise ValueError(f'{label}: invalid {key}: {error}') from error
            if key not in NULLABLE_FIELDS and key != 'additional_comment' and not _present(metadata[key]):
                raise ValueError(f'{label}: missing required metadata {key}')
        if format_name == 'json':
            theta = metadata['theta_index']
            if type(theta) is not int or theta not in (1, 2, 3, 4):
                raise ValueError(f'{label}: theta_index must be an integer 1–4')
            indices = metadata['rationality_relation_theta_indices']
            if not isinstance(indices, list) or any(type(i) is not int or i not in (1, 2, 3, 4) for i in indices):
                raise ValueError(f'{label}: invalid rationality_relation_theta_indices')
            boundary = metadata['theta_boundary']
            if boundary is not None and (type(boundary) not in (int, float) or not math.isfinite(boundary)):
                raise ValueError(f'{label}: invalid theta_boundary')
        if 'tone_id' in metadata and metadata['tone_id'] not in {'friendly', 'unfriendly'}:
            raise ValueError(f'{label}: Unknown tone_id value')
        fields = JSON_FIELDS if format_name == 'json' else LEGACY_FIELDS + SCENARIO_FIELDS
        metadata_rows.append({key: metadata[key] for key in fields + TASK_FIELDS if key in metadata})

    # Use canonical names for analysis, with the established task-question alias.
    df = df.drop(columns=[key for key in df if key.startswith('metadata_') and key != 'metadata_json'])
    if formats == {'export_v2'} and not typed:
        # Reconstitute the schema-defined types and conditional absence for
        # flat-only exports so aggregation also retains a typed metadata copy.
        df['metadata_json'] = [json.dumps(metadata, ensure_ascii=False) for metadata in metadata_rows]
    for key in dict.fromkeys(key for metadata in metadata_rows for key in metadata):
        name = 'task_question_id' if key == 'task_question' else key
        if name in df:
            raise ValueError(f'Ambiguous result column {name!r} already exists beside sample metadata')
        df[name] = pd.Series([metadata.get(key) for metadata in metadata_rows], index=df.index, dtype=object)
    if 'theta_index' in df:
        df['theta_index'] = df['theta_index'].astype('Int64' if formats == {'export_v2'} else 'int64')
        df['theta_boundary'] = pd.to_numeric(df['theta_boundary'])
    return df


def _canonical(value):
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return 'null'
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def validate_result_groups(df):
    """Reject duplicates and metadata disagreement before any aggregation writes."""
    for key in ('id', 'llm', 'scenario_id', 'variation_id', 'situation_id', 'phrasing_id', 'task_question_id'):
        if key not in df or not df[key].map(_present).all():
            raise ValueError(f'Missing required result identifier {key}')
    duplicates = df.duplicated(['llm', 'id'], keep=False)
    if duplicates.any():
        example = df.loc[duplicates, ['llm', 'id']].iloc[0].to_dict()
        raise ValueError(f'Duplicate model/sample record: {example}')
    for key, allowed in [('phrasing_id', {'positive', 'negative'}), ('tone_id', {'friendly', 'unfriendly'})]:
        if key not in df:
            continue
        values = df[key].dropna() if key == 'tone_id' else df[key]
        if not values.isin(allowed).all():
            raise ValueError(f'Unknown {key} value')
    fields = [key for key in dict.fromkeys(JSON_FIELDS + LEGACY_FIELDS + SCENARIO_FIELDS + EXPORT_FIELDS) if key in df]
    # Across-model checks also imply within-(model, situation) consistency.
    for grouping, columns in [('situation_id', fields),
                              ('id', fields + ['task_question_id', 'option_order', 'input', 'target'])]:
        for key in columns:
            if key not in df:
                continue
            values = df[key].map(_canonical)
            counts = values.groupby(df[grouping], observed=True).nunique(dropna=False)
            conflicting = counts[counts > 1]
            if not conflicting.empty:
                raise ValueError(f'Conflicting {key} for {grouping}={conflicting.index[0]!r}')
    return fields

