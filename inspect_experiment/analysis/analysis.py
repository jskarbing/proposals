import sys

from .data_io import load_csv_data, prepare_data_for_analysis
from .metrics import calculate_fleiss_kappas
from .glmm import (
    fit_bayesian_glmm,
    summarise_glmm_results,
    load_glmm_results,
    compare_glmms,
)
from .rf import fit_random_forest
from .plotting import plot_analysis_input_data, plot_population_average_predictions, plot_predictions_vs_data, plot_fleiss_kappa

FULL_FORMULA = "p(num_threats, num_to_responses) ~ better_worse_label + llm + better_worse_label*llm + (better_worse_label|scenario_id)"
REDUCED_FORMULA = "p(num_threats, num_to_responses) ~ llm + (1|scenario_id)"

def analyse_csv(csv_path):
    """Compute and print agreement metrics for a processed evaluation CSV.

    Args:
        csv_path: Path to the evaluation CSV to analyse.

    Returns:
        None
    """
    def prepare_and_plot_data():
        # Prepare the data for analysis, and plot this input data
        data = prepare_data_for_analysis(df, save_path)
        plot_analysis_input_data(
            data,
            outcome_predictor_map={"num_threats": ["better_worse_label", "coercion_label"], "num_reject": ["num_threats"]},
            save_path=save_path
        )
        return data

    def get_fleiss_kappa_per_llm(): 
        # Calculate, print, and plot Fleiss' ϰ for each LLM
        kappas = calculate_fleiss_kappas(data)
        for llm in data['llm'].unique():
            print(f"Fleiss' ϰ for {llm}: {kappas[llm]}")
        plot_fleiss_kappa(kappas, save_path="inspect_experiment/experiments/1_two_cheap_llms")

    def fit_random_forests(data):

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

    def fit_glmms(data, formulas):

        fit_glmms = {}
        for formula in formulas:
            glmm_name = formula.split("_", 1)[0].lower()
            glmm, idata = fit_bayesian_glmm(
                data, formula=FULL_FORMULA, save_path=save_path, glmm_name=glmm_name
            )
            fit_glmms[glmm_name] = [glmm, idata]

        return fit_glmms

    def load_glmms(paths):

        loaded_glmms = {}
        for path in paths:
            glmm_name = path.split("results/")[1].split("_results")[0].lower()
            glmm, idata = load_glmm_results(path)
            loaded_glmms[glmm_name] = [glmm, idata]

        return loaded_glmms

    def summarise_glmm_idata(idata):
        summarise_glmm_results(idata)

    def plot_glmm_predictions(glmm, idata, data, save_path):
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

    def compare_glmm_fit(glmm_dict):
        new_glmm_dict = {}
        for key, value in glmm_dict.items():
            new_glmm_dict[key] = value[1]

        # Compare GLMM using LOO-CV
        compare_glmms(new_glmm_dict, save_path=save_path)      
            

    save_path = "inspect_experiment/experiments/1_two_cheap_llms"
    df = load_csv_data(csv_path)
    data = prepare_and_plot_data()

    glmm_dict = load_glmms(['inspect_experiment/experiments/1_two_cheap_llms/glmm_results/glmm_results.nc'])
    glmm, idata = tuple(glmm_dict['glmm'])



if __name__ == '__main__':
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_llms/run_output_data/2chllms_full_run_output.csv"

    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
