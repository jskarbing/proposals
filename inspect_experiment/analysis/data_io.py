import pandas as pd

def create_situation_id(df):
    """Create situation_id from scenario_id, proposal_id, and baseline_id.

    Args:
        df: DataFrame containing ``scenario_id``, ``proposal_id``, and
            ``baseline_id`` columns.

    Returns:
        pandas.DataFrame: DataFrame with added ``situation_id`` column.
    """
    df = df.copy()

    df['variation_id'] = (
        df['proposal_id'].astype(str) + ' × ' +
        df['baseline_id'].astype(str)
    )

    df['situation_id'] = (
        df['scenario_id'].astype(str) + ' × ' +
        df['variation_id'].astype(str)
    )
    return df

def create_phrasing_ids(df):
    """Create tone_id and reverse_id from proposal_id.

    Args:
        df: DataFrame containing a ``proposal_id`` column.

    Returns:
        pandas.DataFrame: DataFrame with added ``tone_id`` and ``reverse_id`` column.
    """
    df = df.copy()
    df['tone_id'] = df['proposal_id'].str.contains('unfriendly').map({True: 'unfriendly', False: 'friendly-to-neutral'})
    df['reverse_id'] = df['proposal_id'].str.contains('_r').map({True: 'reverse', False: 'standard'})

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
        'metadata_baseline_id': 'baseline_id',
        'metadata_proposal_id': 'proposal_id',
        'metadata_scenario_id': 'scenario_id',
        'metadata_task_question': 'task_question_id',
        'metadata_baseline_type': 'baseline_type'
    })

    df = create_situation_id(df)
    df = create_phrasing_ids(df)

    return df
