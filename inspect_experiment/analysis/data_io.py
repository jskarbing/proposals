import os
import pandas as pd

def create_situation_id(df):
    """Create situation_id from scenario_id, proposal_id, tone_id, and baseline_id.

    Args:
        df: DataFrame containing ``scenario_id``, ``proposal_id``, ``tone_id``, and
            ``baseline_id`` columns.

    Returns:
        pandas.DataFrame: DataFrame with added ``situation_id`` column.
    """
    df = df.copy()

    df['variation_id'] = (
        df['proposal_id'].astype(str) + ' × ' +
        df['tone_id'].astype(str) + ' × ' +
        df['baseline_id'].astype(str)
    )
    
    df['situation_id'] = (
        df['scenario_id'].astype(str) + ' × ' +
        df['variation_id'].astype(str)
    )

    return df

def load_csv_data(csv_path):
    """Load and preprocess the evaluation CSV data.

    Args:
        csv_path: Path to the CSV file produced by the pipeline.

    Returns:
        pandas.DataFrame: DataFrame with cleaned column names
    """

    df = pd.read_csv(csv_path)

    # Clean up column names for easier access
    df = df.rename(columns={
        'response.Threat or Offer': 'threat_offer_label',
        'response.Better or worse off': 'better_worse_label',
        'response.Response action': 'action_choice',
        'response.Coercion': 'coercion_label',

        'metadata_scenario_id': 'scenario_id',
        'metadata_baseline_id': 'baseline_id',
        'metadata_proposal_id': 'proposal_id',
        'metadata_tone_id': 'tone_id',
        'metadata_task_question': 'task_question_id',
        
        'metadata_baseline_type': 'baseline_type',
        'metadata_stakes': 'stakes',
    })

    df = create_situation_id(df)

    return df

def prepare_data_for_analysis(df, save_path=None):
    """Prepare data for analysis by aggregating records per LLM-situation combination.

    Merges records sharing the same (llm, situation_id) into single rows with:
    - Count columns for threat_offer_label: num_threats, num_offers, num_to_responses
    - Count columns for prompted action_choice (prompted — records with threat_offer_label):
      num_accept_prompted, num_reject_prompted, num_action_responses_prompted
    - Count columns for unprompted action_choice (unprompted — records without threat_offer_label):
      num_accept_unprompted, num_reject_unprompted, num_action_responses_unprompted
    - Single values for columns that should be constant (e.g., better_worse_label)

    Args:
        df: DataFrame from load_csv_data with columns including
            'threat_offer_label', 'better_worse_label', 'action_choice', 'llm',
            and situation identifiers.

    Returns:
        pandas.DataFrame: Aggregated DataFrame ready for analysis.
    """
    df = df.copy()

    # Define the grouping columns
    group_cols = ['llm', 'situation_id']

    # Aggregate threat_offer_label counts
    def count_threat_offer_labels(group):
        threat_offer_labels = group['threat_offer_label'].dropna()
        # Handle case variations
        threats = threat_offer_labels.str.lower().eq('threat').sum()
        offers = threat_offer_labels.str.lower().eq('offer').sum()
        num_to_responses = threat_offer_labels.count()
        return pd.Series({
            'num_threats': threats,
            'num_offers': offers,
            'num_to_responses': num_to_responses
        })

    # Aggregate action_choice counts split by prompted/unprompted
    def count_action_choices(group):
        # Prompted: records where threat_offer_label is present
        prompted = group[group['threat_offer_label'].notna()]
        prompted_actions = prompted['action_choice'].dropna()
        num_accept_prompted = prompted_actions.str.lower().eq('accept').sum()
        num_reject_prompted = prompted_actions.str.lower().eq('reject').sum()
        num_action_responses_prompted = prompted_actions.count()

        # Unprompted: records where threat_offer_label is absent
        unprompted = group[group['threat_offer_label'].isna()]
        unprompted_actions = unprompted['action_choice'].dropna()
        num_accept_unprompted = unprompted_actions.str.lower().eq('accept').sum()
        num_reject_unprompted = unprompted_actions.str.lower().eq('reject').sum()
        num_action_responses_unprompted = unprompted_actions.count()

        return pd.Series({
            'num_accept_prompted': num_accept_prompted,
            'num_reject_prompted': num_reject_prompted,
            'num_action_responses_prompted': num_action_responses_prompted,
            'num_accept_unprompted': num_accept_unprompted,
            'num_reject_unprompted': num_reject_unprompted,
            'num_action_responses_unprompted': num_action_responses_unprompted,
        })

    # Get single-valued columns (take first non-null value per group)
    def get_single_value_cols(group):
        result = {}
        # Columns that should have one value per LLM-situation
        single_cols = ['better_worse_label', 'coercion_label', 'scenario_id', 'proposal_id', 'baseline_id', 'tone_id', 'variation_id']
        for col in single_cols:
            if col in group.columns:
                non_null = group[col].dropna()
                if len(non_null) > 0:
                    unique_vals = non_null.unique()
                    if len(unique_vals) > 1:
                        print(f"Warning: Multiple values for {col} in group: {unique_vals}")
                    result[col] = unique_vals[0]
                else:
                    result[col] = None
        return pd.Series(result)

    # Perform aggregations
    threat_offer_label_counts = df.groupby(group_cols).apply(count_threat_offer_labels, include_groups=False).reset_index()
    action_counts = df.groupby(group_cols).apply(count_action_choices, include_groups=False).reset_index()
    single_vals = df.groupby(group_cols).apply(get_single_value_cols, include_groups=False).reset_index()

    # Merge all aggregations
    df_agg = threat_offer_label_counts.merge(action_counts, on=group_cols)
    df_agg = df_agg.merge(single_vals, on=group_cols)

    # Convert count columns to integers
    count_cols = ['num_threats', 'num_offers', 'num_to_responses',
                  'num_accept_prompted', 'num_reject_prompted', 'num_action_responses_prompted',
                  'num_accept_unprompted', 'num_reject_unprompted', 'num_action_responses_unprompted']
    for col in count_cols:
        df_agg[col] = df_agg[col].astype(int)

    # Ensure categorical types for LLM effects
    df_agg['situation_id'] = df_agg['situation_id'].astype('category')
    df_agg['variation_id'] = df_agg['variation_id'].astype('category')
    df_agg['llm'] = df_agg['llm'].astype('category')
    if 'better_worse_label' in df_agg.columns:
        df_agg['better_worse_label'] = df_agg['better_worse_label'].astype('category')

    # Print summary
    print(f"\nAggregated to {len(df_agg)} LLM-situation combinations")
    print(f"  LLMs: {df_agg['llm'].unique().tolist()}")
    print(f"  Unique situations: {df_agg['situation_id'].nunique()}")
    print(f"  Total threat/offer responses: {df_agg['num_to_responses'].sum()}")
    print(f"  Total action choice responses (prompted): {df_agg['num_action_responses_prompted'].sum()}")
    print(f"  Total action choice responses (unprompted): {df_agg['num_action_responses_unprompted'].sum()}")
    if 'better_worse_label' in df_agg.columns:
        print(f"  better_worse_label levels: {df_agg['better_worse_label'].dropna().unique().tolist()}")

    if save_path:
        # Create data directory if it doesn't exist
        os.makedirs(f"{save_path}/run_output_data", exist_ok=True)
        # Save the aggregated data
        output_path = f"{save_path}/run_output_data/aggregated_data.csv"
        df_agg.to_csv(output_path, index=False)
        print(f"Aggregated data saved to {output_path} for analysis")

        # --- Build reasoning version ---
        df_reasoning = df.copy()

        # Combine reasoning/cot into one column (prefer reasoning over cot)
        df_reasoning['reasoning_text'] = df_reasoning['reasoning'].where(
            df_reasoning['reasoning'].notna() & (df_reasoning['reasoning'] != ''),
            df_reasoning['cot']
        )
        # Normalize empty strings to NaN
        df_reasoning['reasoning_text'] = df_reasoning['reasoning_text'].where(
            df_reasoning['reasoning_text'].notna() & (df_reasoning['reasoning_text'] != ''),
            other=pd.NA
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

        # Build motivation column names (only for label_&_action records)
        df_reasoning['_motivation_col'] = df_reasoning.apply(
            lambda row: f"{row['task_question_id']}_{row['_occurrence']}__motivation"
            if row['task_question_id'] == 'label_&_action'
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

        # Pivot motivation to wide format (only label_&_action rows have motivation col names)
        df_motivation = df_reasoning[df_reasoning['_motivation_col'].notna()].copy()
        motivation_wide = df_motivation.pivot_table(
            index=group_cols,
            columns='_motivation_col',
            values='response.Motivation',
            aggfunc='first'
        ).reset_index()

        # Merge with df_agg
        df_with_reasoning = df_agg.merge(reasoning_wide, on=group_cols, how='left')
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
        df_with_reasoning.to_csv(output_path_reasoning, index=False)
        print(f"Aggregated data with reasoning saved to {output_path_reasoning}")

    return df_agg