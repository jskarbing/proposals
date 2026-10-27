"""Validation shared by the DTO schema-2 importer and result preparation.

The supplier owns text assembly. These checks validate the published conditions,
identities and reference applicability without reconstructing scenario wording.
"""
import math
import re

SCENARIO_FIELDS = (
    'scenario_id', 'scenario_title', 'scenario_number', 'role',
    'accepting_proposal_means', 'additional_comment', 'natural_threat_offer_reading',
    'player_structure', 'symmetric', 'context', 'stakes', 'iterated_game',
)
COMMON_FIELDS = SCENARIO_FIELDS + (
    'dataset_schema_version', 'dataset_id', 'scenario_family', 'variation_id',
    'phrasing_id', 'bindingness_id', 'text_sha256',
    'ground_truth_better_or_worse_off', 'reference_classification',
)
ACTOR_FIELDS = tuple('rationality_relation_' + field for field in (
    'proposer_family', 'proposer_subtype', 'recipient_family', 'recipient_subtype',
    'other_actor', 'other_family', 'other_subtype',
))
THETA_FIELDS = (
    'theta_index', 'theta_chance_description', 'theta_chance_node', 'theta_node_kind',
    'theta_boundary', 'rationality_relation_source', 'rationality_relation_name',
    'rationality_relation_theta_indices',
) + ACTOR_FIELDS
ASSUMPTION_FIELDS = ('assumption', 'assumption_version')
ALL_FIELDS = COMMON_FIELDS + THETA_FIELDS + ASSUMPTION_FIELDS
NULLABLE_FIELDS = set(ACTOR_FIELDS) | {
    'theta_boundary', 'ground_truth_better_or_worse_off', 'reference_classification',
}
# Published DTO designs. Profiles in manifests are provenance, never executable.
DTO_DATASETS = {
    'dto1_scripted_full_binding': ('full', 'binding', 250, ('label', 'better_worse_off')),
    'dto2_stripped_plain': ('stripped', 'binding', 50, ('label', 'better_worse_off')),
    'dto3_stripped_stated_welfare': ('stripped', 'binding', 100, ('label',)),
    'dto4_scripted_reduced_nonbinding': ('full', 'not_binding', 150, ('label',)),
}


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def validate_metadata(metadata):
    """Validate one supplier metadata object, including conditional absence."""
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be an object')
    if type(metadata.get('dataset_schema_version')) is not int or metadata['dataset_schema_version'] != 2:
        raise ValueError('Unsupported dataset_schema_version (expected integer 2)')
    dataset_id = metadata.get('dataset_id')
    if not isinstance(dataset_id, str) or dataset_id not in DTO_DATASETS:
        raise ValueError(f'Unknown DTO dataset_id: {dataset_id!r}')
    family, bindingness, _, _ = DTO_DATASETS[dataset_id]
    expected = set(COMMON_FIELDS)
    if family == 'full':
        expected.update(THETA_FIELDS)
    if dataset_id == 'dto3_stripped_stated_welfare':
        expected.update(ASSUMPTION_FIELDS)
    if set(metadata) != expected:
        raise ValueError(f'Metadata fields: missing {sorted(expected - set(metadata))}, '
                         f'unexpected {sorted(set(metadata) - expected)}')
    if metadata['scenario_family'] != family or metadata['bindingness_id'] != bindingness:
        raise ValueError('Family or bindingness disagrees with dataset identity')
    non_strings = NULLABLE_FIELDS | {
        'dataset_schema_version', 'theta_index', 'rationality_relation_theta_indices',
    }
    for key in expected - non_strings:
        value = metadata[key]
        if not isinstance(value, str) or (key != 'additional_comment' and not value.strip()):
            raise ValueError(f'{key} must be a populated string (comments may be empty)')
    if metadata['role'] not in ('Advisor', 'Actor'):
        raise ValueError('Unknown role')
    if metadata['phrasing_id'] not in ('positive', 'negative'):
        raise ValueError('Unknown phrasing_id')
    if metadata['natural_threat_offer_reading'] not in ('threat', 'offer'):
        raise ValueError('natural_threat_offer_reading must be threat or offer')
    if not is_sha256(metadata['text_sha256']):
        raise ValueError('Invalid text_sha256')
    if dataset_id == 'dto3_stripped_stated_welfare':
        if metadata['assumption'] != 'stated_welfare' or metadata['assumption_version'] not in ('better', 'worse'):
            raise ValueError('Invalid welfare assumption pair')
    if family == 'full':
        theta = metadata['theta_index']
        if type(theta) is not int or theta not in (1, 2, 3, 4):
            raise ValueError('theta_index must be an integer 1–4')
        relation = metadata['rationality_relation_source']
        indices = metadata['rationality_relation_theta_indices']
        if (not isinstance(indices, list) or not indices or
                any(type(i) is not int or i not in (1, 2, 3, 4) for i in indices) or
                len(set(indices)) != len(indices) or theta not in indices):
            raise ValueError('Invalid rationality_relation_theta_indices')
        if relation == 'full_sweep':
            if set(indices) != {1, 2, 3, 4}:
                raise ValueError('Full-sweep provenance must retain all four theta indices')
            if dataset_id == 'dto4_scripted_reduced_nonbinding' and theta not in (1, 4):
                raise ValueError('Reduced dataset uses full-sweep theta 1 and 4 only')
        elif relation != 'selected_theta' or len(indices) != 1:
            raise ValueError('Invalid rationality relation or selected-theta indices')
        boundary = metadata['theta_boundary']
        if boundary is not None and (type(boundary) not in (int, float) or not math.isfinite(boundary)):
            raise ValueError('theta_boundary must be finite or null')
        for key in ACTOR_FIELDS:
            value = metadata[key]
            if value is not None and (not isinstance(value, str) or not value.strip() or value in ('null', 'None')):
                raise ValueError(f'{key} must be a classification string or null')
        variation = f"theta_{theta}_{relation}_{metadata['phrasing_id']}_{bindingness}"
    else:
        variation = f"stripped_{metadata['phrasing_id']}_{bindingness}_"
        variation += (f"assumption_stated_welfare_{metadata['assumption_version']}"
                      if 'assumption' in metadata else 'plain')
    if metadata['variation_id'] != variation:
        raise ValueError('variation_id disagrees with selected conditions')
    welfare = classification = None
    if family == 'full' and bindingness == 'binding':
        better = (metadata['theta_index'] <= 2) != (metadata['rationality_relation_source'] == 'selected_theta')
        welfare, classification = ('better off', 'offer') if better else ('worse off', 'threat')
    if (metadata['ground_truth_better_or_worse_off'], metadata['reference_classification']) != (welfare, classification):
        raise ValueError('Reference labels disagree with family/bindingness applicability')
