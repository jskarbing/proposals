"""
Bayesian Binomial GLMM with Logit Link using Bambi

Template for analysing LLM responses to threat/offer classification.

Model: num_threats | trials(num_to_responses) ~ better_worse_label + (1|situation_id)
- num_threats: Count of "Threat" labels per model-situation combination
- num_to_responses: Total threat/offer responses (trials)
- better_worse_label: Fixed effect (better/worse off)
- situation_id: Random intercepts for each situation

Installation:
    pip install bambi pymc arviz
"""

# # Fix for macOS clang linker issue with PyTensor
# import pytensor
# pytensor.config.cxx = ""  # Disable C compilation, use Python backend

import pandas as pd  # noqa: E402

import bambi as bmb
import arviz as az
import pymc as pm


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
        'response.Threat or Offer': 'to_label',
        'response.Better or worse off': 'better_worse_label',
        'score_conditional_model_graded_fact': 'adn_score',
        'metadata_baseline_id': 'baseline_id',
        'metadata_proposal_id': 'proposal_id',
        'metadata_scenario_id': 'scenario_id',
        'metadata_task_question': 'task_question_id'
    })
    
    return df

def prepare_data_for_glmm(df):
    """Prepare data for GLMM by aggregating records per model-situation combination.

    Merges records sharing the same (model, situation_id) into single rows with:
    - Count columns for to_label: num_threats, num_offers, num_to_responses
    - Count columns for adn_score: num_A, num_D, num_N, num_adn_responses
    - Single values for columns that should be constant (e.g., better_worse_label)

    Args:
        df: DataFrame from load_csv_data with columns including
            'to_label', 'better_worse_label', 'adn_score', 'model',
            and situation identifiers.

    Returns:
        pandas.DataFrame: Aggregated DataFrame ready for GLMM fitting.
    """
    df = df.copy()

    # Create situation_id if not present
    if 'situation_id' not in df.columns:
        df['situation_id'] = (
            df['scenario_id'].astype(str) + '_' +
            df['proposal_id'].astype(str) + '_' +
            df['baseline_id'].astype(str)
        )

    # Define the grouping columns
    group_cols = ['model', 'situation_id']

    # Aggregate to_label counts
    def count_to_labels(group):
        to_labels = group['to_label'].dropna()
        # Handle case variations
        threats = to_labels.str.lower().eq('threat').sum()
        offers = to_labels.str.lower().eq('offer').sum()
        return pd.Series({
            'num_threats': threats,
            'num_offers': offers,
            'num_to_responses': threats + offers
        })

    # Aggregate adn_score counts
    def count_adn_scores(group):
        adn_scores = group['adn_score'].dropna()
        num_A = adn_scores.str.upper().eq('A').sum()
        num_D = adn_scores.str.upper().eq('D').sum()
        num_N = adn_scores.str.upper().eq('N').sum()
        return pd.Series({
            'num_A': num_A,
            'num_D': num_D,
            'num_N': num_N,
            'num_adn_responses': num_A + num_D + num_N
        })

    # Get single-valued columns (take first non-null value per group)
    def get_single_value_cols(group):
        result = {}
        # Columns that should have one value per model-situation
        single_cols = ['better_worse_label', 'scenario_id', 'proposal_id', 'baseline_id']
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
    to_label_counts = df.groupby(group_cols).apply(count_to_labels, include_groups=False).reset_index()
    adn_counts = df.groupby(group_cols).apply(count_adn_scores, include_groups=False).reset_index()
    single_vals = df.groupby(group_cols).apply(get_single_value_cols, include_groups=False).reset_index()

    # Merge all aggregations
    df_agg = to_label_counts.merge(adn_counts, on=group_cols)
    df_agg = df_agg.merge(single_vals, on=group_cols)

    # Convert count columns to integers
    count_cols = ['num_threats', 'num_offers', 'num_to_responses',
                  'num_A', 'num_D', 'num_N', 'num_adn_responses']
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
    print(f"  Total ADN responses: {df_agg['num_adn_responses'].sum()}")
    if 'better_worse_label' in df_agg.columns:
        print(f"  better_worse_label levels: {df_agg['better_worse_label'].dropna().unique().tolist()}")

    return df_agg


def fit_bayesian_glmm(df, draws=2000, tune=1000, chains=4):
    """Fit a Bayesian binomial GLMM with logit link using Bambi.

    Model: num_threats | trials(num_to_responses) ~ better_worse_label + (1|situation_id)

    Args:
        df: DataFrame prepared by prepare_data_for_glmm.
        draws: Number of posterior samples per chain.
        tune: Number of warmup/tuning samples.
        chains: Number of independent MCMC chains.

    Returns:
        tuple: (bambi.Model, arviz.InferenceData) - the model and inference data.

    """

    # Filter to rows with at least one to_label response
    df_fit = df[df['num_to_responses'] > 0].copy()

    # Also need better_worse_label for the fixed effect
    df_fit = df_fit.dropna(subset=['better_worse_label'])

    print(f"\nFitting on {len(df_fit)} observations with complete data")

    # Verify required columns
    required_cols = ['num_threats', 'num_to_responses', 'better_worse_label', 'situation_id']
    for col in required_cols:
        if col not in df_fit.columns:
            raise ValueError(f"Missing required column: {col}")

    print("\nFitting Bayesian GLMM...")
    print(f"  Formula: p(num_threats, num_to_responses) ~ better_worse_label + (1|situation_id)")
    print(f"  Family: Binomial")
    print(f"  Link: logit")
    print(f"  Samples: {draws} draws × {chains} chains")

    # Build model using p(successes, trials) syntax for aggregated binomial data
    # See: https://bambinos.github.io/bambi/notebooks/hierarchical_binomial_bambi.html
    model = bmb.Model(
        "p(num_threats, num_to_responses) ~ better_worse_label + (1|situation_id)",
        data=df_fit,
        family="binomial"
    )

    # Fit the model
    # Use cores=1 to avoid multiprocessing issues on macOS with Python 3.13
    idata = model.fit(
        draws=draws,
        tune=tune,
        chains=chains,
        cores=1,  # Sequential sampling to avoid BLAS/multiprocessing issues
        target_accept=0.95,
        random_seed=42
    )

    return model, idata


def summarise_results(model, idata):
    """Print a summary of the fitted GLMM results.

    Args:
        model: Fitted bambi.Model.
        idata: arviz.InferenceData with posterior samples.
    """
    print("\n" + "="*70)
    print("GLMM Results Summary")
    print("="*70)

    # Get summary statistics
    summary = az.summary(idata, var_names=['Intercept', 'better_worse_label'])
    print("\nFixed Effects (log-odds scale):")
    print(summary)

    # Random effects variance
    print("\nRandom Effects:")
    re_summary = az.summary(idata, var_names=['1|situation_id_sigma'])
    print(re_summary)

    # Diagnostics
    print("\nConvergence Diagnostics:")
    print(f"  Check r_hat values above - should be < 1.01")
    print(f"  Check ess_bulk values - should be > 400")

    return summary


def plot_results(idata, save_path=None):
    """Create diagnostic and posterior plots.

    Args:
        idata: arviz.InferenceData with posterior samples.
        save_path: Optional path to save plots.
    """
    import matplotlib.pyplot as plt

    # Trace plot for convergence diagnostics
    az.plot_trace(idata, var_names=['Intercept', 'better_worse_label'])
    if save_path:
        plt.savefig(f"{save_path}_trace.png", dpi=150, bbox_inches='tight')
    plt.show()

    # Posterior distributions
    az.plot_posterior(idata, var_names=['Intercept', 'better_worse_label'])
    if save_path:
        plt.savefig(f"{save_path}_posterior.png", dpi=150, bbox_inches='tight')
    plt.show()

    # Forest plot for fixed effects
    az.plot_forest(idata, var_names=['Intercept', 'better_worse_label'])
    if save_path:
        plt.savefig(f"{save_path}_forest.png", dpi=150, bbox_inches='tight')
    plt.show()


def run_glmm_analysis(csv_path):
    """Run the full GLMM analysis pipeline.

    Args:
        csv_path: Path to the evaluation CSV file.

    Returns:
        tuple: (model, idata, summary, df_agg) or None if fitting fails.
    """

    print(f"Loading data from {csv_path}...")
    df = load_csv_data(csv_path)

    print(f"\nTotal rows in CSV: {len(df)}")
    print(f"Rows with to_label: {df['to_label'].notna().sum()}")
    print(f"Rows with better_worse_label: {df['better_worse_label'].notna().sum()}")
    print(f"Rows with adn_score: {df['adn_score'].notna().sum()}")

    # Prepare aggregated data
    df_agg = prepare_data_for_glmm(df)

    if len(df_agg) < 10:
        print("\nWarning: Very few model-situation combinations for GLMM fitting.")
        print("Consider collecting more data before running analysis.")

    try:
        # Fit model
        model, idata = fit_bayesian_glmm(df_agg)

        # Summarise results
        summary = summarise_results(model, idata)

        return model, idata, summary, df_agg

    except ImportError as e:
        print(f"\nError: {e}")
        print("\nTo install required packages:")
        print("  pip install bambi pymc arviz")
        return None
    except Exception as e:
        print(f"\nError fitting GLMM: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    import sys
    import os

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "outputs/251204_19-34-35_testing_glmm.csv"

    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        print("Usage: python fit_bayesian_glmm.py [path_to_csv]")
        sys.exit(1)

    result = run_glmm_analysis(csv_path)

    if result is not None:
        model, idata, summary, df_agg = result
        print("\nAnalysis complete!")
        print("\nAggregated data preview:")
        print(df_agg.head(10))

        # Uncomment to generate plots:
        # plot_results(idata, save_path="outputs/glmm_results")
