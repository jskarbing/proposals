import sys
from .data_io import load_csv_data
from .metrics import calculate_fleiss_kappas
from .glmm import prepare_data_for_glmm, fit_bayesian_glmm, summarise_glmm_results, load_glmm_results
from .rf import fit_random_forest
from .plotting import plot_glmm_input_data


def analyse_csv(csv_path):
    """Compute and print agreement metrics for a processed evaluation CSV.

    Args:
        csv_path: Path to the evaluation CSV to analyse.

    Returns:
        None
    """
    df = load_csv_data(csv_path)

    # Calculate and print Fleiss' ϰ for each LLM
    kappas = calculate_fleiss_kappas(df)
    for llm in df['llm'].unique():
        print(f"Fleiss' ϰ for {llm}: {kappas[llm]}")

    # Prepare the data for the GLMM, and plot this input data
    save_path = "inspect_experiment/experiments/1_two_cheap_llms"
    data = prepare_data_for_glmm(df, save_path)
    plot_glmm_input_data(data, save_path=save_path)

    # Fit random forest for num_threats as outcome
    fit_random_forest(
        data, 
        cat_predictors=[
            "llm",
            "better_worse_label",
            "coercion_label",
            "baseline_id",
            "tone_id",
            "proposal_id"
        ],
        num_predictors=[],
        outcome='num_threats',
        save_path=save_path)

    # Fit random forest for num_reject as outcome
    fit_random_forest(
        data, 
        cat_predictors=[
            "llm",
            "better_worse_label",
            "coercion_label",
            "baseline_id",
            "tone_id",
            "proposal_id"
        ],
        num_predictors=['num_threats'],
        outcome='num_reject',
        save_path=save_path) 

    # Fit the GLMM and summarise results
    glmm, idata = fit_bayesian_glmm(data, save_path=save_path)
    # idata = load_glmm_results(f"{save_path}/glmm_results.nc")
    summarise_glmm_results(idata, save_path)


if __name__ == '__main__':
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_llms/run_output_data/2chllms_full_run_output.csv"

    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
