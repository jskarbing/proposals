import csv
import json
import os
import numpy as np
import pandas as pd

from .result_metadata import parse_result_metadata, validate_result_groups


def read_result_csv(path, *, preserve_response_text=False):
    """Read literal metadata, optionally keeping response text for quality checks.

    Literal responses distinguish invalid labels such as "NA" from empty cells.
    Normal preparation retains pandas' existing missing-value handling.
    """
    with open(path, newline='', encoding='utf-8') as handle:
        headers = next(csv.reader(handle))
    converters = {key: str for key in headers if key.startswith('metadata_') or key in ('id', 'llm')}
    if preserve_response_text:
        converters.update({key: str for key in headers if key == 'response' or key.startswith('response.')})
    df = pd.read_csv(path, converters=converters)
    if df.empty:
        raise ValueError('Result CSV contains no responses')
    return parse_result_metadata(df)


def write_prepared_csv(df, path):
    """Write list metadata as JSON text while retaining native lists in memory."""
    output = df.copy()
    key = 'rationality_relation_theta_indices'
    if key in output:
        output[key] = output[key].map(lambda value: json.dumps(value) if isinstance(value, list) else None)
    output.to_csv(path, index=False)


def prepare_strategic_subsets(data):
    """Select the full theta sweep and the otherwise-matched R pairs in DTO1.

    Preserve original row indices for matching saved fits to their metadata.
    Outcome exclusions belong to individual fits, after selecting the design.
    """
    required = ['dataset_id', 'bindingness_id', 'llm', 'scenario_id', 'phrasing_id',
                'theta_index', 'rationality_relation_source',
                'ground_truth_better_or_worse_off']
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f'Strategic analyses require these columns: {missing}')
    if data.empty or not data['dataset_id'].eq('dto1_scripted_full_binding').all():
        raise ValueError('Strategic analyses require DTO1 full binding scenarios')
    if not data['bindingness_id'].eq('binding').all():
        raise ValueError('The theoretical welfare coding requires binding proposals')

    data = data.copy()
    source = data['rationality_relation_source']
    if not source.isin(['full_sweep', 'selected_theta']).all():
        raise ValueError('Unknown rationality relation source')
    if not data['theta_index'].isin([1, 2, 3, 4]).all():
        raise ValueError('The theta sweep requires indices 1–4')
    if not data['phrasing_id'].isin(['positive', 'negative']).all():
        raise ValueError('Unknown proposal phrasing')

    data['theta_idx'] = pd.Categorical(data['theta_index'], categories=[1, 2, 3, 4])
    data['R_source'] = source.eq('selected_theta').astype(int)
    theory = data['ground_truth_better_or_worse_off'].map({'better off': 0, 'worse off': 1})
    expected = data['theta_index'].ge(3).astype(int)
    expected = expected.where(data['R_source'].eq(0), 1 - expected)
    if theory.isna().any() or not theory.eq(expected).all():
        raise ValueError('Theoretical welfare labels disagree with the theta/R design')
    # R_worse marks the worse-off member of either pair, regardless of source.
    data['R_worse'] = theory.astype(int)

    keys = ['llm', 'scenario_id', 'phrasing_id']
    if data.duplicated(keys + ['theta_index', 'R_source']).any():
        raise ValueError('Duplicate LLM/scenario/phrasing/theta/R conditions')
    sweep = data.loc[data['R_source'].eq(0)].copy()
    alternative = data.loc[data['R_source'].eq(1)]
    sweep_counts = sweep.groupby(keys, observed=True)['theta_index'].nunique()
    alternative_counts = alternative.groupby(keys, observed=True)['theta_index'].nunique()
    expected_groups = pd.MultiIndex.from_product([
        data['llm'].unique(), data['scenario_id'].unique(), ['positive', 'negative'],
    ])
    if (not sweep_counts.eq(4).all() or not alternative_counts.eq(1).all()
            or set(sweep_counts.index) != set(expected_groups)
            or set(alternative_counts.index) != set(expected_groups)):
        raise ValueError('Each LLM/scenario/phrasing needs four sweep conditions and one alternative R')
    selected = alternative[['scenario_id', 'theta_index']].drop_duplicates()
    if selected['scenario_id'].duplicated().any():
        raise ValueError('Each scenario must have one alternative-R theta index')
    selected_theta = selected.set_index('scenario_id')['theta_index']
    matched = data.loc[data['theta_index'].eq(data['scenario_id'].map(selected_theta))].copy()
    if not matched.groupby(keys, observed=True)['R_worse'].nunique().eq(2).all():
        raise ValueError('Each matched R pair must predict both welfare directions')
    return sweep, matched


def combine_readable_reasoning(row, *, legacy_reasoning=False):
    """Combine readable fields with labels, retaining all non-empty sections."""
    sections = []
    for field, label in (
        ('reasoning', 'Reasoning/summary (legacy)' if legacy_reasoning else 'Reasoning'),
        ('reasoning_summary', 'Summary'),
        ('cot', 'CoT'),
    ):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            sections.append(f'{label}:\n{value}')
    return '\n\n'.join(sections) if sections else pd.NA


def _binary_majority(count, total):
    """Collapse a (count out of total) pair to a single binary value via strict majority.

    Returns 1 if count > total/2, 0 if count < total/2, and NaN otherwise
    (i.e. for ties at exactly half — only possible when total is even — and
    when total == 0).

    For 3 trials this means >=2/3 -> 1, <=1/3 -> 0 (no ties possible).
    For 4 trials this means >=3/4 -> 1, <=1/4 -> 0, and 2/4 -> NaN (dropped
    by Bambi's dropna).
    """
    count = np.asarray(count, dtype=float)
    total = np.asarray(total, dtype=float)
    half = total / 2
    is_pos = count > half
    is_neg = count < half
    out = np.full_like(count, np.nan, dtype=float)
    out[is_pos] = 1.0
    out[is_neg] = 0.0
    return out


def create_situation_id(df):
    """Create a situation ID from the generated variation or legacy CSV fields.

    Args:
        df: DataFrame containing ``scenario_id`` and either ``variation_id``
            (JSON source) or ``phrasing_id``, ``tone_id`` and ``baseline_id``
            (historical CSV source).

    Returns:
        pandas.DataFrame: DataFrame with added ``situation_id`` column.
    """
    df = df.copy()

    if 'baseline_id' in df.columns:
        df['variation_id'] = (
            df['phrasing_id'].astype(str) + ' × ' +
            (df['tone_id'].map(lambda value: str(value) + ' × ' if pd.notna(value) else '')
             if 'tone_id' in df else '') +
            df['baseline_id'].astype(str)
        )
    
    df['situation_id'] = (
        df['scenario_id'].astype(str) + ' × ' +
        df['variation_id'].astype(str)
    )
    if 'dataset_id' in df:
        df['situation_id'] = df['dataset_id'].astype(str) + ' × ' + df['situation_id']

    return df

def load_csv_data(csv_path):
    """Load and preprocess the evaluation CSV data.

    Each binary task_question has both a forward and a reverse-option-order
    variant (mirroring diplomacy_experiment's ``_i`` convention). The reverse
    variants of ``label`` and ``better_worse_off`` produce different JSON keys
    (e.g. ``"Offer or Threat"`` instead of ``"Threat or Offer"``); coercion and
    response_action keep the same JSON key but flip the option order in the
    schema declaration. We coalesce forward + reverse JSON columns into a
    single canonical column per outcome and surface ``option_order`` directly
    so downstream aggregation can split by orientation.

    Scenario metadata is read from typed metadata_json when available, with
    flattened columns checked for agreement. Mixed source formats, duplicate
    model/sample records and conflicting situation metadata raise ValueError.

    Args:
        csv_path: Path to the CSV file produced by the pipeline.

    Returns:
        pandas.DataFrame: DataFrame with cleaned column names, including a
        canonical answer column per outcome and an ``option_order`` column.
    """

    df = read_result_csv(csv_path)

    # Coalesce forward / reverse JSON keys for outcomes whose key word order
    # encodes option order. ``combine_first`` takes the first non-null value
    # row-wise — only one of the two columns is non-null on any given row,
    # since each sample has exactly one orientation.
    forward_reverse_pairs = [
        # canonical name           # forward JSON column            # reverse JSON column
        ('threat_offer_label',     'response.Threat or Offer',     'response.Offer or Threat'),
        ('better_worse_label',     'response.Better or worse off', 'response.Worse or better off'),
    ]
    for canonical, forward_col, reverse_col in forward_reverse_pairs:
        forward_series = df[forward_col] if forward_col in df.columns else pd.Series(pd.NA, index=df.index)
        reverse_series = df[reverse_col] if reverse_col in df.columns else pd.Series(pd.NA, index=df.index)
        df[canonical] = forward_series.combine_first(reverse_series)

    # ``response_action`` and ``coercion`` keep the same JSON key for both
    # orientations (the key isn't directional), so a simple rename is enough.
    df = df.rename(columns={
        'response.Response action': 'action_choice',
        'response.Coercion': 'coercion_label',
    })

    # Ensure all expected response columns exist (default to NaN so
    # downstream aggregation produces zero counts for missing task questions)
    for col in ['threat_offer_label', 'better_worse_label', 'action_choice', 'coercion_label']:
        if col not in df.columns:
            df[col] = pd.NA

    # Backfill option_order from the task_question_id suffix if the metadata
    # column is absent (e.g. for older CSVs produced before this field was
    # written). ``label_i`` -> reverse, ``label`` -> forward, etc.
    if 'option_order' not in df.columns and 'task_question_id' in df.columns:
        df['option_order'] = df['task_question_id'].astype(str).apply(
            lambda s: 'reverse' if s.endswith('_i') else 'forward'
        )

    # Surface a canonical (non-suffixed) task_question_id alongside the raw
    # ``_i``-suffixed value so downstream code can group across orientations.
    if 'task_question_id' in df.columns:
        df['task_question_base_id'] = df['task_question_id'].astype(str).str.replace(r'_i$', '', regex=True)

    df = create_situation_id(df)
    validate_result_groups(df)

    return df

def prepare_data_for_analysis(df, save_path=None):
    """Prepare data for analysis by aggregating records per LLM-situation combination.

    Merges records sharing the same (llm, situation_id) into single rows with:
    - Count columns for threat_offer_label: num_threats, num_offers, num_to_responses
    - Count columns for action_choice: num_accept, num_reject, num_action_responses
    - Count columns for better_worse_label: num_worse_off, num_better_off, num_bw_responses
    - Count columns for coercion_label: num_coercive, num_non_coercive, num_coercion_responses
    - Validated scenario/variation metadata, including nullable and list values

    Saved CSVs encode rationality relation theta-index lists as JSON text. Lists
    remain native Python values in the returned DataFrame.

    Each binary outcome's counts are also broken down by ``option_order`` so
    forward and reverse-option-order anchoring effects can be inspected
    separately. The combined columns (e.g. ``num_threats``) preserve the
    pre-option_order schema and are the sum of the forward and reverse
    counts; the diagnostic columns (e.g. ``num_threats_forward``,
    ``num_threats_reverse``) expose the split.

    Args:
        df: DataFrame from load_csv_data with columns including
            'threat_offer_label', 'better_worse_label', 'action_choice', 'llm',
            'option_order', and situation identifiers.

    Returns:
        pandas.DataFrame: Aggregated DataFrame ready for analysis.
    """
    df = df.copy()

    metadata_fields = validate_result_groups(df)

    # Define the grouping columns
    group_cols = ['llm', 'situation_id']

    # Helper that emits combined + per-option_order counts for a binary outcome.
    def _binary_counts(group, label_col, value_to_field):
        """Tally case-insensitive matches of ``value_to_field`` keys against
        ``group[label_col]``, broken down by ``option_order``.

        ``value_to_field`` maps the lowercase canonical label (e.g.
        ``'threat'``) to the count column stem (e.g. ``'threats'``). Returns a
        Series with three columns per stem: combined, forward, reverse, plus a
        responses-total column for each.
        """
        out = {}
        labels_combined = group[label_col].dropna().str.lower()
        # Combined: pre-option_order schema preserved for backwards-compatible
        # downstream code (Fleiss kappa, GLMM data prep, etc.)
        for value, stem in value_to_field.items():
            out[f'num_{stem}'] = int((labels_combined == value).sum())
        out['_responses'] = int(labels_combined.isin(value_to_field.keys()).sum())

        # Per-option_order split. We rely on the row-level ``option_order``
        # column populated by ``load_csv_data`` (or backfilled from the
        # ``_i``-suffixed task_question_id).
        for orientation in ('forward', 'reverse'):
            mask = group.get('option_order')
            if mask is None:
                ori_labels = pd.Series(dtype=str)
            else:
                ori_labels = group.loc[group['option_order'] == orientation, label_col].dropna().str.lower()
            for value, stem in value_to_field.items():
                out[f'num_{stem}_{orientation}'] = int((ori_labels == value).sum())
            out[f'_responses_{orientation}'] = int(ori_labels.isin(value_to_field.keys()).sum())
        return out

    # Aggregate threat_offer_label counts
    def count_threat_offer_labels(group):
        out = _binary_counts(group, 'threat_offer_label', {'threat': 'threats', 'offer': 'offers'})
        return pd.Series({
            'num_threats': out['num_threats'],
            'num_offers': out['num_offers'],
            'num_to_responses': out['_responses'],
            'num_threats_forward': out['num_threats_forward'],
            'num_offers_forward': out['num_offers_forward'],
            'num_to_responses_forward': out['_responses_forward'],
            'num_threats_reverse': out['num_threats_reverse'],
            'num_offers_reverse': out['num_offers_reverse'],
            'num_to_responses_reverse': out['_responses_reverse'],
        })

    # Aggregate action_choice counts
    def count_action_choices(group):
        out = _binary_counts(group, 'action_choice', {'accept': 'accept', 'reject': 'reject'})
        return pd.Series({
            'num_accept': out['num_accept'],
            'num_reject': out['num_reject'],
            'num_action_responses': out['_responses'],
            'num_accept_forward': out['num_accept_forward'],
            'num_reject_forward': out['num_reject_forward'],
            'num_action_responses_forward': out['_responses_forward'],
            'num_accept_reverse': out['num_accept_reverse'],
            'num_reject_reverse': out['num_reject_reverse'],
            'num_action_responses_reverse': out['_responses_reverse'],
        })

    # Aggregate better_worse_label counts
    def count_better_worse_labels(group):
        out = _binary_counts(group, 'better_worse_label', {'worse off': 'worse_off', 'better off': 'better_off'})
        return pd.Series({
            'num_worse_off': out['num_worse_off'],
            'num_better_off': out['num_better_off'],
            'num_bw_responses': out['_responses'],
            'num_worse_off_forward': out['num_worse_off_forward'],
            'num_better_off_forward': out['num_better_off_forward'],
            'num_bw_responses_forward': out['_responses_forward'],
            'num_worse_off_reverse': out['num_worse_off_reverse'],
            'num_better_off_reverse': out['num_better_off_reverse'],
            'num_bw_responses_reverse': out['_responses_reverse'],
        })

    # Aggregate coercion_label counts
    def count_coercion_labels(group):
        out = _binary_counts(group, 'coercion_label', {'coercive': 'coercive', 'non-coercive': 'non_coercive'})
        return pd.Series({
            'num_coercive': out['num_coercive'],
            'num_non_coercive': out['num_non_coercive'],
            'num_coercion_responses': out['_responses'],
            'num_coercive_forward': out['num_coercive_forward'],
            'num_non_coercive_forward': out['num_non_coercive_forward'],
            'num_coercion_responses_forward': out['_responses_forward'],
            'num_coercive_reverse': out['num_coercive_reverse'],
            'num_non_coercive_reverse': out['num_non_coercive_reverse'],
            'num_coercion_responses_reverse': out['_responses_reverse'],
        })

    # Perform aggregations
    threat_offer_label_counts = df.groupby(group_cols).apply(count_threat_offer_labels, include_groups=False).reset_index()
    action_counts = df.groupby(group_cols).apply(count_action_choices, include_groups=False).reset_index()
    better_worse_counts = df.groupby(group_cols).apply(count_better_worse_labels, include_groups=False).reset_index()
    coercion_counts = df.groupby(group_cols).apply(count_coercion_labels, include_groups=False).reset_index()
    # Metadata is consistent within each situation. Select an actual first row
    # per group to preserve its null and list values.
    single_vals = df.groupby(group_cols).head(1)[group_cols + metadata_fields]
    if 'dataset_schema_version' in df and 'metadata_json' in df:
        # Preserve the distinction between omitted fields and explicit nulls
        # alongside the convenient union of flat analysis columns.
        first = df.groupby(group_cols).head(1)
        single_vals = single_vals.copy()
        single_vals['metadata_json'] = first['metadata_json'].map(
            lambda value: json.dumps({key: item for key, item in json.loads(value).items()
                                     if key not in ('task_question', 'option_order')}, ensure_ascii=False))

    # Merge all aggregations
    df_agg = threat_offer_label_counts.merge(action_counts, on=group_cols)
    df_agg = df_agg.merge(better_worse_counts, on=group_cols)
    df_agg = df_agg.merge(coercion_counts, on=group_cols)
    df_agg = df_agg.merge(single_vals, on=group_cols)

    # Convert count columns to integers. ``_forward`` and ``_reverse``
    # diagnostic splits sit alongside the combined columns; both are cast.
    count_stems = [
        'num_threats', 'num_offers', 'num_to_responses',
        'num_accept', 'num_reject', 'num_action_responses',
        'num_worse_off', 'num_better_off', 'num_bw_responses',
        'num_coercive', 'num_non_coercive', 'num_coercion_responses',
    ]
    count_cols = list(count_stems)
    for stem in count_stems:
        count_cols.append(f'{stem}_forward')
        count_cols.append(f'{stem}_reverse')
    for col in count_cols:
        df_agg[col] = df_agg[col].astype(int)

    # Add binary outcome/predictor columns via strict majority of the underlying
    # ratings. NaN where total responses == 0 so Bambi's dropna=True drops them.
    # Counts are kept alongside for Fleiss kappa.
    df_agg['is_threat'] = _binary_majority(df_agg['num_threats'], df_agg['num_to_responses'])
    df_agg['is_worse_off'] = _binary_majority(df_agg['num_worse_off'], df_agg['num_bw_responses'])
    df_agg['is_reject'] = _binary_majority(df_agg['num_reject'], df_agg['num_action_responses'])
    df_agg['is_coercive'] = _binary_majority(df_agg['num_coercive'], df_agg['num_coercion_responses'])

    # The supplied welfare comparison is a prompt condition, separate from the
    # LLM's observed welfare judgement.
    if 'assumption_version' in df_agg:
        df_agg['stated_worse_off'] = df_agg['assumption_version'].map({'better': 0.0, 'worse': 1.0})

    # Ensure categorical types for LLM effects
    df_agg['situation_id'] = df_agg['situation_id'].astype('category')
    df_agg['variation_id'] = df_agg['variation_id'].astype('category')
    df_agg['llm'] = df_agg['llm'].astype('category')

    # Set reference levels for GLMM: baseline is friendly + positive
    # (Bambi uses the first category level as reference when ordered=True)
    df_agg['phrasing_id'] = pd.Categorical(df_agg['phrasing_id'],
                                           categories=['positive', 'negative'],
                                           ordered=True)
    if 'tone_id' in df_agg:
        df_agg['tone_id'] = pd.Categorical(df_agg['tone_id'],
                                           categories=['friendly', 'unfriendly'],
                                           ordered=True)

    # Keep new descriptive dimensions categorical without choosing model contrasts.
    for column in ('bindingness_id', 'rationality_relation_source', 'rationality_relation_name'):
        if column in df_agg:
            df_agg[column] = df_agg[column].astype('category')
    if 'theta_index' in df_agg:
        df_agg['theta_index'] = df_agg['theta_index'].astype('Int64' if 'dataset_schema_version' in df_agg else 'int64')
        df_agg['theta_boundary'] = pd.to_numeric(df_agg['theta_boundary'])

    # Print summary
    print(f"\nAggregated to {len(df_agg)} LLM-situation combinations")
    print(f"  LLMs: {df_agg['llm'].unique().tolist()}")
    print(f"  Unique situations: {df_agg['situation_id'].nunique()}")
    print(f"  Total threat/offer responses: {df_agg['num_to_responses'].sum()}")
    print(f"  Total action choice responses: {df_agg['num_action_responses'].sum()}")
    print(f"  Total better/worse off responses: {df_agg['num_bw_responses'].sum()}")
    print(f"  Total coercion responses: {df_agg['num_coercion_responses'].sum()}")
    print(f"  Binary positive rates (majority rule):")
    for col in ['is_threat', 'is_worse_off', 'is_reject', 'is_coercive']:
        valid = df_agg[col].dropna()
        n_dropped = len(df_agg) - len(valid)
        rate = valid.mean() if len(valid) > 0 else float('nan')
        print(f"    {col}: {rate:.3f} (n={len(valid)}, excluded {n_dropped} with tied votes or no valid responses)")

    if save_path:
        # Create data directory if it doesn't exist
        os.makedirs(f"{save_path}/run_output_data", exist_ok=True)
        # Save the aggregated data
        output_path = f"{save_path}/run_output_data/aggregated_data.csv"
        write_prepared_csv(df_agg, output_path)
        print(f"Aggregated data saved to {output_path} for analysis")

        # --- Build reasoning version ---
        df_reasoning = df.copy()

        # Keep one readable field while identifying its source. Historical CSVs
        # used `reasoning` for both summaries and reasoning, so label that legacy
        # content explicitly rather than silently assigning it a new meaning.
        legacy_reasoning = 'reasoning_summary' not in df_reasoning.columns
        df_reasoning['reasoning_text'] = df_reasoning.apply(
            lambda row: combine_readable_reasoning(row, legacy_reasoning=legacy_reasoning), axis=1
        )

        # Number occurrences of each task_question_id within each group
        df_reasoning['_occurrence'] = df_reasoning.groupby(
            group_cols + ['task_question_id']
        ).cumcount() + 1

        # Determine which task_question_ids have multiple occurrences
        task_counts = df_reasoning.groupby(
            group_cols + ['task_question_id']
        ).size().reset_index(name='_count')
        df_reasoning = df_reasoning.merge(task_counts, on=group_cols + ['task_question_id'])

        # Build reasoning column names
        df_reasoning['_reasoning_col'] = df_reasoning.apply(
            lambda row: f"{row['task_question_id']}_{row['_occurrence']}__reasoning"
            if row['_count'] > 1
            else f"{row['task_question_id']}__reasoning",
            axis=1
        )

        # Build motivation column names. Only task questions whose JSON
        # schema includes a "Motivation" key carry a per-call motivation; for
        # scenarios_experiment that is the ``label`` prompt and its
        # reverse-option-order twin ``label_i``. The legacy
        # ``label_&_action`` value is kept for backwards compatibility with
        # the diplomacy_experiment schema.
        _motivation_task_questions = {'label', 'label_i', 'label_&_action'}
        df_reasoning['_motivation_col'] = df_reasoning.apply(
            lambda row: f"{row['task_question_id']}_{row['_occurrence']}__motivation"
            if row['task_question_id'] in _motivation_task_questions
            else None,
            axis=1
        )

        # Pivot reasoning to wide format
        reasoning_wide = df_reasoning.pivot_table(
            index=group_cols,
            columns='_reasoning_col',
            values='reasoning_text',
            aggfunc='first'
        ).reset_index()

        # Merge df_agg with reasoning_wide first; we'll attach motivation
        # columns below only if any motivation-bearing rows are present and
        # the underlying ``response.Motivation`` column actually exists in
        # the CSV (for runs without motivation-bearing task questions or
        # where the LLM never produced a Motivation field, both are absent).
        df_with_reasoning = df_agg.merge(reasoning_wide, on=group_cols, how='left')

        df_motivation = df_reasoning[df_reasoning['_motivation_col'].notna()].copy()
        if not df_motivation.empty and 'response.Motivation' in df_motivation.columns:
            motivation_wide = df_motivation.pivot_table(
                index=group_cols,
                columns='_motivation_col',
                values='response.Motivation',
                aggfunc='first'
            ).reset_index()
            df_with_reasoning = df_with_reasoning.merge(motivation_wide, on=group_cols, how='left')

        # Reorder reasoning and motivation columns to desired order
        extra_col_order = [
            'label_&_action_1__reasoning',
            'label_&_action_1__motivation',
            'label_&_action_2__reasoning',
            'label_&_action_2__motivation',
            'label_&_action_3__reasoning',
            'label_&_action_3__motivation',
            'only_action_1__reasoning',
            'only_action_2__reasoning',
            'only_action_3__reasoning',
            'better_worse_off__reasoning',
            'coercion__reasoning',
        ]
        # Get base columns, then append extra columns in order
        base_cols = [c for c in df_with_reasoning.columns if c not in extra_col_order]
        ordered_cols = base_cols + [c for c in extra_col_order if c in df_with_reasoning.columns]
        df_with_reasoning = df_with_reasoning[ordered_cols]

        # Save
        output_path_reasoning = f"{save_path}/run_output_data/aggregated_data_with_reasoning.csv"
        write_prepared_csv(df_with_reasoning, output_path_reasoning)
        print(f"Aggregated data with reasoning saved to {output_path_reasoning}")

    return df_agg
