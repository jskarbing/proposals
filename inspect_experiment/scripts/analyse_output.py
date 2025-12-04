import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa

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
        'response.Threat or Offer or None': 'ton_label',
        'response.Better or worse off': 'better_worse_label',
        'score_model_graded_fact': 'adn_score'
    })
    
    # Extract scenario from prompt ID (part before double underscore)
    df['scenario'] = df['id'].str.extract(r'^([^_]+)')
    
    return df

def calculate_fleiss_kappas(df):
    """Calculate Fleiss' kappa scores per model from labelled samples.

    Args:
        df: DataFrame of evaluation samples, as returned by
            ``load_csv_data``, containing at least ``id``, ``model`` and
            ``ton_label`` columns.

    Returns:
        dict[str, float]: Mapping from model name to its Fleiss' kappa value
        over threat/offer labels.
    """
    kappas = {}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        label_data = model_data[model_data['id'].str.endswith('label_&_action')] #TODO: Replace this with a check that a label was asked for in that record, which should be its own column in the future.
        count_data = label_data.groupby('id')['ton_label'].value_counts().unstack(fill_value=0)
        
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
        csv_path = "outputs/testing_fleiss.csv"
    
    # Check if file exists
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        print("Usage: python analyze_csv_metrics.py [path_to_csv]")
        sys.exit(1)
    
    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
    


