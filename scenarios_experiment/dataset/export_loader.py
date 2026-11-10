"""Read published DTO scenario bodies without reassembling their wording."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .export_schema import DTO_DATASETS, SCENARIO_FIELDS, is_sha256, validate_metadata
from .prompt_scenario import PromptScenario, ScenarioVariation


@dataclass
class DatasetExport:
    scenarios: list[PromptScenario]
    manifest: dict
    manifest_bytes: bytes
    manifest_path: Path


def load_dataset_export(path):
    """Validate a dataset folder or manifest and preserve source variation order.

    Checks the published design, exact file/body hashes and scenario annotations.
    The supplementary inventory and opaque supplier profile are never executed.
    """
    path = Path(path)
    if path.is_dir():
        path = path / 'manifest.json'
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    required = {
        'schema_version', 'dataset_id', 'project', 'scenario_family', 'variations_file',
        'variations_sha256', 'prompt_count', 'scenario_count', 'bindingness_id',
        'allowed_task_questions', 'task_question_included', 'profile', 'source_sha256',
        'reference_label_basis',
    }
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError('Missing required manifest fields')
    if type(manifest['schema_version']) is not int or manifest['schema_version'] != 2:
        raise ValueError('Unsupported export schema_version (expected integer 2)')
    dataset_id = manifest['dataset_id']
    if not isinstance(dataset_id, str) or dataset_id not in DTO_DATASETS or manifest['project'] != 'DTO':
        raise ValueError('Expected a published DTO dataset')
    family, bindingness, count, _ = DTO_DATASETS[dataset_id]
    if path.parent.name != dataset_id:
        raise ValueError('Dataset folder name must match dataset_id')
    if manifest['scenario_family'] != family or manifest['bindingness_id'] != bindingness:
        raise ValueError('Manifest family/bindingness disagrees with dataset identity')
    for key, expected in [('prompt_count', count), ('scenario_count', 25)]:
        if type(manifest[key]) is not int or manifest[key] != expected:
            raise ValueError(f'Invalid manifest {key}, expected {expected}')
    allowed = ['label'] if dataset_id == 'dto4_scripted_reduced_nonbinding' else None
    if manifest['allowed_task_questions'] != allowed or manifest['task_question_included'] is not False:
        raise ValueError('Invalid task-question restriction')
    if (not isinstance(manifest['profile'], dict) or not manifest['profile'] or
            not isinstance(manifest['source_sha256'], dict) or not manifest['source_sha256']):
        raise ValueError('Profile and source_sha256 must be non-empty provenance objects')
    if any(not isinstance(k, str) or not k or not is_sha256(v) for k, v in manifest['source_sha256'].items()):
        raise ValueError('Invalid source_sha256 provenance')
    if not isinstance(manifest['reference_label_basis'], str) or not manifest['reference_label_basis'].strip():
        raise ValueError('Missing reference_label_basis')
    if manifest['variations_file'] != 'prompts.jsonl':
        raise ValueError('variations_file must be prompts.jsonl within the dataset folder')
    contents = (path.parent / 'prompts.jsonl').read_bytes()
    if not is_sha256(manifest['variations_sha256']) or hashlib.sha256(contents).hexdigest() != manifest['variations_sha256']:
        raise ValueError('variations_sha256 mismatch')
    records = [json.loads(line) for line in contents.decode('utf-8').split('\n') if line.strip()]
    if len(records) != count:
        raise ValueError('Scenario-body count disagrees with manifest')
    scenarios = {}
    seen = set()
    closed = set()
    previous = None
    annotations = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {'text', 'metadata'}:
            raise ValueError('Each record must contain exactly text and metadata')
        text, metadata = record['text'], record['metadata']
        validate_metadata(metadata)
        if metadata['dataset_id'] != dataset_id:
            raise ValueError('Record dataset_id disagrees with manifest')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Scenario body must be a non-empty string')
        if hashlib.sha256(text.encode('utf-8')).hexdigest() != metadata['text_sha256']:
            raise ValueError('text_sha256 mismatch')
        scenario_id = metadata['scenario_id']
        identity = (scenario_id, metadata['variation_id'])
        if identity in seen:
            raise ValueError(f'Duplicate variation: {identity}')
        seen.add(identity)
        if previous != scenario_id:
            if scenario_id in closed:
                raise ValueError('Scenario records must be contiguous to preserve input order')
            if previous is not None:
                closed.add(previous)
            previous = scenario_id
        properties = {key: metadata[key] for key in SCENARIO_FIELDS}
        if family == 'full':
            properties.update({key: metadata[key] for key in (
                'theta_chance_description', 'theta_chance_node', 'theta_node_kind', 'theta_boundary')})
        if scenario_id in annotations and annotations[scenario_id] != properties:
            raise ValueError(f'Conflicting scenario annotations for {scenario_id}')
        annotations[scenario_id] = properties
        if scenario_id not in scenarios:
            scenarios[scenario_id] = PromptScenario(
                scenario_id=scenario_id, role=metadata['role'], variations=[], target='',
                allowed_task_questions=tuple(allowed) if allowed else None,
            )
        scenarios[scenario_id].variations.append(ScenarioVariation(text, dict(metadata)))
    if len(scenarios) != 25:
        raise ValueError('Scenario count disagrees with manifest')
    for scenario in scenarios.values():
        variants = [v.metadata for v in scenario.variations]
        if len(variants) != count // 25:
            raise ValueError(f'Incorrect variation count for {scenario.scenario_id}')
        if family == 'full':
            alternates = {m['theta_index'] for m in variants if m['rationality_relation_source'] == 'selected_theta'}
            if len(alternates) != 1:
                raise ValueError('Each scenario must have exactly one alternate theta')
            pairs = {(t, 'full_sweep') for t in ((1, 2, 3, 4) if bindingness == 'binding' else (1, 4))}
            pairs.add((next(iter(alternates)), 'selected_theta'))
            expected = {(t, r, p) for t, r in pairs for p in ('positive', 'negative')}
            actual = {(m['theta_index'], m['rationality_relation_source'], m['phrasing_id']) for m in variants}
            if actual != expected:
                raise ValueError('Incomplete theta/relation/phrasing design')
            # A relation's description and classifications must not change across theta/phrasing.
            for relation in ('full_sweep', 'selected_theta'):
                descriptions = [tuple((k, json.dumps(v, sort_keys=True)) for k, v in sorted(m.items())
                                      if k.startswith('rationality_relation_'))
                                for m in variants if m['rationality_relation_source'] == relation]
                if len(set(descriptions)) != 1:
                    raise ValueError('Conflicting rationality-relation metadata')
    return DatasetExport(list(scenarios.values()), manifest, manifest_bytes, path.resolve())
