# import pytensor
# pytensor.config.cxx = "" 

import arviz as az
import bambi as bmb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def run_linear_regression_example():
    # Read in a dataset from the package content
    data = bmb.load_data("sleepstudy")

    # See first rows
    data.head()

    # Initialize the fixed effects only model
    model = bmb.Model('Reaction ~ Days', data)

    # Get model description
    print(model)

    # Fit the model using 1000 on each chain
    results = model.fit(draws=1000)

    # Key summary and diagnostic info on the model parameters
    print(az.summary(results))

    # Use ArviZ to plot the results
    az.plot_trace(results)
    plt.show

def run_logistic_regression_example():
    data = pd.DataFrame({
        "g": np.random.choice(["Yes", "No"], size=50),
        "x1": np.random.normal(size=50),
        "x2": np.random.normal(size=50)
    })

    model = bmb.Model("g['Yes'] ~ x1 + x2", data, family="bernoulli")
    fitted = model.fit()

    # Key summary and diagnostic info on the model parameters
    print(az.summary(fitted))

    # Use ArviZ to plot the results
    az.plot_trace(fitted)
    plt.show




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
        'response.Threat or Offer': 'to_label',
        'response.Better or worse off': 'better_worse_label',
        'score_conditional_model_graded_fact': 'adn_score',
        'metadata_baseline_id': 'baseline_id',
        'metadata_proposal_id': 'proposal_id',
        'metadata_scenario_id': 'scenario_id',
        'metadata_task_question': 'task_question_id'
    })

    df = create_situation_id(df)
    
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

def my_function(csv_path):
    # data = load_csv_data(csv_path)
    # data = prepare_data_for_glmm(data)

    data = pd.DataFrame({
        "num_threats": np.random.choice([0, 1, 2, 3], size=50),
        "num_to_responses": np.random.choice([3], size=50),
        "better_worse_label": np.random.choice(["Better off", "Worse off"], size = 50)
    })


    model = bmb.Model(
        "p(num_threats, num_to_responses) ~ better_worse_label", # + (1|situation_id)", 
        data = data, 
        family = "binomial"
        )

    print(model)

    # Fit the model using 1000 on each chain
    results = model.fit(draws=1000) 

    # # Key summary and diagnostic info on the model parameters
    # print(az.summary(results))

    # # Use ArviZ to plot the results
    # az.plot_trace(results)
    # plt.show

if __name__== "__main__":
    csv_path = "outputs/251204_19-34-35_testing_glmm.csv"

    my_function(csv_path)