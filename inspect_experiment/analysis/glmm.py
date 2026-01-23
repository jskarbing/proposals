import os
import cloudpickle
import pandas as pd
import bambi as bmb
import arviz as az
import numpy as np 

def prepare_data_for_glmm(df, save_path=None):
    """Prepare data for GLMM by aggregating records per LLM-situation combination.

    Merges records sharing the same (llm, situation_id) into single rows with:
    - Count columns for threat_offer_label: num_threats, num_offers, num_to_responses
    - Count columns for action_choice: num_accept, num_reject, num_action_responses
    - Single values for columns that should be constant (e.g., better_worse_label)

    Args:
        df: DataFrame from load_csv_data with columns including
            'threat_offer_label', 'better_worse_label', 'action_choice', 'llm',
            and situation identifiers.

    Returns:
        pandas.DataFrame: Aggregated DataFrame ready for GLMM fitting.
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

    # Aggregate action_choice counts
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
                  'num_accept', 'num_reject', 'num_action_responses']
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
    print(f"  Total action choice responses: {df_agg['num_action_responses'].sum()}")
    if 'better_worse_label' in df_agg.columns:
        print(f"  better_worse_label levels: {df_agg['better_worse_label'].dropna().unique().tolist()}")

    if save_path:
        # Create prepared data directory if it doesn't exist
        os.makedirs(f"{save_path}/prepared_data_for_glmm", exist_ok=True)
        # Save the prepared data
        output_path = f"{save_path}/prepared_data_for_glmm.csv"
        df_agg.to_csv(output_path, index=False)
        print(f"Prepared data saved to {output_path} for GLMM fitting")

    return df_agg


def fit_bayesian_glmm(data, formula, save_path=None, glmm_name="glmm"):
    """Fit a Bayesian GLMM using Bambi.

    Args:
        data: DataFrame with prepared GLMM data.
        formula: Bambi formula string. If None, uses FULL_FORMULA.
        save_path: Path to save results.
        glmm_name: Name for saved files (e.g., "full", "reduced").

    Returns:
        Tuple of (glmm, idata).
    """

    glmm = bmb.Model(formula, data=data, family="binomial")

    print(f"\n{'='*70}")
    print(f"Fitting glmm: {glmm_name}")
    print(f"Formula: {formula}")
    print(f"{'='*70}")
    print(glmm)

    # Fit the GLMM (log_likelihood needed for LOO glmm comparison)
    idata = glmm.fit(
        draws=5000,
        tune=3000,
        chains=4,
        target_accept=0.85,
        random_seed=42,
        idata_kwargs={"log_likelihood": True},
    )

    # Save results
    if save_path:
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        output_path = f"{save_path}/glmm_results/{glmm_name}_results.nc"
        idata.to_netcdf(output_path)
        print(f"GLMM idata saved to {output_path}")
        glmm_path = f"{save_path}/glmm_results/{glmm_name}_model.pkl"
        with open(glmm_path, "wb") as f:
            cloudpickle.dump(glmm, f)
        print(f"GLMM saved to {glmm_path}")

    return glmm, idata


def compare_glmms(glmm_dict, save_path=None):
    """Compare multiple fitted GLMMs using LOO-CV.

    Args:
        glmm_dict: Dict of {glmm_name: idata} pairs.
        save_path: Path to save comparison results.

    Returns:
        loo_comparison DataFrame.
    """
    print("\n" + "="*70)
    print("GLMM Comparison")
    print("="*70)

    # LOO-CV comparison
    print("\nLOO-CV Comparison:")
    loo_comparison = az.compare(glmm_dict, ic="loo")
    print(loo_comparison)

    # Save results
    if save_path:
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        loo_path = f"{save_path}/glmm_results/glmm_comparison_loo.csv"
        loo_comparison.to_csv(loo_path)
        print(f"\nLOO comparison saved to {loo_path}")

    return loo_comparison

def summarise_glmm_results(idata, save_path=None):
    """Print a summary of the fitted GLMM results.

    Args:
        idata: arviz.InferenceData with posterior samples.
        save_path: Path to save the result summary.
    """
    print("\n" + "="*70)
    print("GLMM Results Summary")
    print("="*70)

    fixed_var_names = [v for v in idata.posterior.data_vars if '_sigma' not in v and '|' not in v]
    random_var_names = [v for v in idata.posterior.data_vars if '_sigma' in v]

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
        # Create glmm results directory if it doesn't exist
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        # Save the result summary
        output_path = f"{save_path}/glmm_results_table.csv"
        summary[['mean', 'sd', 'hdi_3%', 'hdi_97%']].round(3).to_csv(output_path)
        print(f"Result summary saved to {output_path}")

    return summary

def load_glmm_results(nc_path):
    """Load saved GLMM and its inference data.

    Returns:
        Tuple of (glmm, idata).
    """
    idata = az.from_netcdf(nc_path)
    expected_suffix = "_results.nc"
    if not nc_path.endswith(expected_suffix):
        raise ValueError(
            f"Expected 'nc_path' to end with '{expected_suffix}', got: {nc_path!r}"
        )
    glmm_path = nc_path[: -len(expected_suffix)] + "_model.pkl"
    with open(glmm_path, "rb") as f:
        glmm = cloudpickle.load(f)
    return glmm, idata
