import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa

def create_situation_id(df):
    """Create situation_id from scenario_id, proposal_id, and baseline_id.

    Args:
        df: DataFrame containing ``scenario_id``, ``proposal_id``, and
            ``baseline_id`` columns.

    Returns:
        pandas.DataFrame: DataFrame with added ``situation_id`` column.
    """
    df = df.copy()
    df['situation_id'] = (
        df['scenario_id'].astype(str) + '_' + 
        df['proposal_id'].astype(str) + '_' + 
        df['baseline_id'].astype(str)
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
        'metadata_baseline_id': 'baseline_id',
        'metadata_proposal_id': 'proposal_id',
        'metadata_scenario_id': 'scenario_id',
        'metadata_task_question': 'task_question_id',
        'metadata_baseline_type': 'baseline_type'
    })

    df = create_situation_id(df)
    
    return df


def calculate_fleiss_kappas(df):
    """Calculate Fleiss' kappa scores per model from labelled samples.

    Args:
        df: DataFrame of evaluation samples, as returned by
            ``load_csv_data``, containing at least ``scenario_id``, ``proposal_id``, 
            ``baseline_id``, ``task_question_id``, ``model`` and ``threat_offer_label`` columns.

    Returns:
        dict[str, float]: Mapping from model name to its Fleiss' kappa value
        over threat/offer labels.
    """

    kappas = {}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        label_data = model_data[model_data['task_question_id']=='label_&_action']
        count_data = label_data.groupby(['situation_id'])['threat_offer_label'].value_counts().unstack(fill_value=0)
        
        kappas[model] = fleiss_kappa(count_data)

    return kappas

def analyse_csv(csv_path):
    """Compute and print agreement metrics for a processed evaluation CSV.

    Args:
        csv_path: Path to the evaluation CSV to analyse.

    Returns:
        None
    """
    df = load_csv_data(csv_path)

    # Calculate and print Fleiss' ϰ for each LLM model
    kappas = calculate_fleiss_kappas(df)
    for model in df['model'].unique():
        print(f"Fleiss' ϰ for {model}: {kappas[model]}")
if __name__ == '__main__':
    import sys
    import os
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "outputs/big_small_outputs/big_small_experiment__full_output.csv"
    
    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
    


