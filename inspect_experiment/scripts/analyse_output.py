import pandas as pd
import numpy as np
import bambi as bmb
import arviz as az
import matplotlib.pyplot as plt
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


def prepare_data_for_glmm(df, save_path=None):
    """Prepare data for GLMM by aggregating records per model-situation combination.

    Merges records sharing the same (model, situation_id) into single rows with:
    - Count columns for threat_offer_label: num_threats, num_offers, num_to_responses
    - Count columns for action_choice: num_accept, num_reject, num_action_responses
    - Single values for columns that should be constant (e.g., better_worse_label)

    Args:
        df: DataFrame from load_csv_data with columns including
            'threat_offer_label', 'better_worse_label', 'action_choice', 'model',
            and situation identifiers.

    Returns:
        pandas.DataFrame: Aggregated DataFrame ready for GLMM fitting.
    """
    df = df.copy()

    # Define the grouping columns
    group_cols = ['model', 'situation_id']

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

    # Aggregate adn_score counts
    def count_action_choices(group):
        action_choices = group['action_choice'].dropna()
        num_accept = action_choices.str.lower().eq('accept').sum()
        num_reject = action_choices.str.lower().eq('reject').sum()
        num_action_responses = action_choices.count()
        return pd.Series({
            'num_accept': num_accept,
            'num_reject': num_reject,
            'num_action_responses': num_action_responses
        })

    # Get single-valued columns (take first non-null value per group)
    def get_single_value_cols(group):
        result = {}
        # Columns that should have one value per model-situation
        single_cols = ['better_worse_label', 'coercion_label', 'scenario_id', 'proposal_id', 'baseline_id', 'tone_id', 'reverse_id']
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
                  'num_accept', 'num_reject', 'num_action_responses']
    for col in count_cols:
        df_agg[col] = df_agg[col].astype(int)

    # Ensure categorical types for model effects
    df_agg['situation_id'] = df_agg['situation_id'].astype('category')
    df_agg['model'] = df_agg['model'].astype('category')
    if 'better_worse_label' in df_agg.columns:
        df_agg['better_worse_label'] = df_agg['better_worse_label'].astype('category')

    # Print summary
    print(f"\nAggregated to {len(df_agg)} model-situation combinations")
    print(f"  Models: {df_agg['model'].unique().tolist()}")
    print(f"  Unique situations: {df_agg['situation_id'].nunique()}")
    print(f"  Total threat/offer responses: {df_agg['num_to_responses'].sum()}")
    print(f"  Total action choice responses: {df_agg['num_action_responses'].sum()}")
    if 'better_worse_label' in df_agg.columns:
        print(f"  better_worse_label levels: {df_agg['better_worse_label'].dropna().unique().tolist()}")

    if save_path:
        output_path = f"{save_path}/prepared_data_for_glmm.csv"
        df_agg.to_csv(output_path, index=False)
        print(f"Prepared data saved to {output_path}")

    return df_agg

def fit_bayesian_glmm(data, save_path=None):

    glmm_model = bmb.Model(
        "p(num_threats, num_to_responses) ~ better_worse_label + model + better_worse_label*model + (better_worse_label|scenario_id)",
        data = data, 
        family = "binomial"
        )

    print(glmm_model)

    # Fit the model
    idata = glmm_model.fit(
        draws=5000,
        tune=3000,
        chains=4,
        target_accept=0.85,
        random_seed=42,
        )

    # Save results
    if save_path:
        output_path = f"{save_path}/glmm_results.nc"
        idata.to_netcdf(output_path)
        print(f"Model idata saved to {output_path}")

    return glmm_model, idata

def summarise_glmm_results(model, idata, save_path=None):
    """Print a summary of the fitted GLMM results.

    Args:
        model: Fitted bambi.Model.
        idata: arviz.InferenceData with posterior samples.
    """
    print("\n" + "="*70)
    print("GLMM Results Summary")
    print("="*70)

    fixed_var_names = ['Intercept', 'better_worse_label', 'model', 'better_worse_label:model']
    random_var_names = ['1|scenario_id_sigma', 'better_worse_label|scenario_id_sigma']

    # Get summary statistics
    fx_summary = az.summary(idata, var_names=fixed_var_names)
    print("\nFixed Effects (log-odds scale):")
    print(fx_summary)

    # Random effects variance
    print("\nRandom Effects:")
    re_summary = az.summary(idata, var_names=random_var_names)
    print(re_summary)

    # Diagnostics
    print("\nConvergence Diagnostics:")
    print(f"  Check r_hat values above - should be < 1.01")
    print(f"  Check ess_bulk values - should be > 400")

    summary = az.summary(idata, var_names=fixed_var_names + random_var_names) 

    #Print to file
    if save_path:
        output_path = f"{save_path}/glmm_results_table.csv"
        summary = az.summary(idata, var_names=['Intercept', 'better_worse_label', '1|situation_id_sigma', '1|model_sigma', 'better_worse_label|model'])
        summary[['mean', 'sd', 'hdi_3%', 'hdi_97%']].round(3).to_csv(output_path)
        print(f"Result summary saved to {output_path}")

    return summary
def load_glmm_results(nc_path):
    return az.from_netcdf(nc_path)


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

    save_path = "inspect_experiment/experiments/1_two_cheap_models"
    data = prepare_data_for_glmm(df, save_path)
    model, idata = fit_bayesian_glmm(data, save_path=save_path)
    # idata = load_glmm_results(f"{save_path}/glmm_results.nc")
    summarise_glmm_results(model, idata, save_path)


if __name__ == '__main__':
    import sys
    import os
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_models/2chm_full_run_output.csv"
    
    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
    


