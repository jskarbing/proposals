import sys

from .data_io import load_csv_data
from .metrics import calculate_fleiss_kappas
from .glmm import (
    prepare_data_for_glmm,
    fit_bayesian_glmm,
    summarise_glmm_results,
    load_glmm_results,
    compare_glmms,
)
from .rf import fit_random_forest
from .plotting import plot_glmm_input_data, plot_population_average_predictions, plot_predictions_vs_data, plot_fleiss_kappa

FULL_FORMULA = "p(num_threats, num_to_responses) ~ better_worse_label + llm + better_worse_label*llm + (better_worse_label|scenario_id)"
REDUCED_FORMULA = "p(num_threats, num_to_responses) ~ llm + (1|scenario_id)"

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
    plot_fleiss_kappa(kappas, save_path="inspect_experiment/experiments/1_two_cheap_llms")

    # Prepare the data for the GLMM, and plot this input data
    save_path = "inspect_experiment/experiments/1_two_cheap_llms"
    data = prepare_data_for_glmm(df, save_path)
    plot_glmm_input_data(
        data,
        outcome_predictor_map={"num_threats": ["better_worse_label"]},
        save_path=save_path
    )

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

    # Fit the full and reduced GLMMs
    full_glmm, full_idata = fit_bayesian_glmm(
        data, formula=FULL_FORMULA, save_path=save_path, glmm_name="full"
    )
    reduced_glmm, reduced_idata = fit_bayesian_glmm(
        data, formula=REDUCED_FORMULA, save_path=save_path, glmm_name="reduced"
    )

    # full_glmm, full_idata = load_glmm_results('inspect_experiment/experiments/1_two_cheap_llms/glmm_results/full_results.nc')
    # reduced_glmm, reduced_idata = load_glmm_results('inspect_experiment/experiments/1_two_cheap_llms/glmm_results/reduced_results.nc')
    glmm, idata = load_glmm_results('inspect_experiment/experiments/1_two_cheap_llms/glmm_results/glmm_results.nc')
    summarise_glmm_results(idata)

    # Plot GLMM population average predictions
    plot_population_average_predictions(
        glmm, idata, data,
        predictor="better_worse_label",
        grouping="llm",
        save_path=save_path
    )

    # Plot GLMM cluster-specific predictions vs observed data
    plot_predictions_vs_data(
        glmm, idata, data,
        predictor="better_worse_label",
        grouping="llm",
        save_path=save_path
    )

    # Compare GLMM using LOO-CV
    compare_glmms({"full": full_idata, "reduced": reduced_idata}, save_path=save_path)

    # Summarise the full GLMM results
    summarise_glmm_results(full_idata, save_path)

if __name__ == '__main__':
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_llms/run_output_data/2chllms_full_run_output.csv"

    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
