import sys

from .data_io import load_csv_data, prepare_data_for_analysis
from .metrics import calculate_fleiss_kappas
from .glmm import (
    GLMMResult,
    fit_bayesian_glmm,
    summarise_glmm_results,
    load_glmm_results,
    compare_glmms,
)
from .rf import fit_random_forest
from .plotting import plot_analysis_input_data, plot_population_average_predictions, plot_predictions_vs_data, plot_fleiss_kappa

LABEL_FORMULAS = {
    "label_full" : "p(num_threats, num_to_responses) ~ llm + better_worse_label + llm*better_worse_label + (better_worse_label|scenario_id)",
    "label_reduced" : "p(num_threats, num_to_responses) ~ llm + (1|scenario_id)",
}

ACTION_FORMULAS = {
    "action_full" : "p(num_reject_unprompted, num_action_responses_unprompted) ~ llm + num_threats + llm*num_threats + (1|scenario_id)",
    "action_reduced" : "p(num_reject_unprompted, num_action_responses_unprompted) ~ llm + (1|scenario_id)",

    "p_action_full" : "p(num_reject_prompted, num_action_responses_prompted) ~ llm + num_threats + llm*num_threats + (1|scenario_id)",
    "p_action_reduced" : "p(num_reject_prompted, num_action_responses_prompted) ~ llm + (1|scenario_id)",
}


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
            outcome_predictor_map={"num_threats": ["better_worse_label", "coercion_label"], "num_reject_unprompted": ["num_threats"], "num_reject_prompted": ["num_threats"]},
            save_path=save_path
        )
        return data

    def report_fleiss_kappas():
        kappas = calculate_fleiss_kappas(data)
        for llm in data['llm'].unique():
            print(f"Fleiss' ϰ for {llm}: {kappas[llm]}")
        plot_fleiss_kappa(kappas, save_path=save_path)

    def fit_random_forests():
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
            outcome='num_reject_unprompted',
            save_path=save_path)

    def fit_glmms(formulas: dict[str, str]):
        results = {}
        for glmm_name, formula in formulas.items():
            glmm_name = glmm_name
            results[glmm_name] = fit_bayesian_glmm(
                data, formula=formula, save_path=save_path, glmm_name=glmm_name
            )
        return results

    def load_glmms(paths):
        loaded_glmms = {}
        for path in paths:
            glmm_name = path.split("results/")[1].split("_results")[0].lower()
            loaded_glmms[glmm_name] = load_glmm_results(path)
        return loaded_glmms

    def summarise_glmm(result: GLMMResult):
        summarise_glmm_results(result.idata)

    def plot_glmm_predictions(result: GLMMResult):
        plot_population_average_predictions(
            result.glmm, result.idata, data,
            predictor="better_worse_label",
            grouping="llm",
            save_path=save_path
        )
        plot_predictions_vs_data(
            result.glmm, result.idata, data,
            predictor="better_worse_label",
            grouping="llm",
            save_path=save_path
        )

    def compare_glmm_fit(glmm_dict):
        idata_dict = {key: result.idata for key, result in glmm_dict.items()}
        compare_glmms(idata_dict, save_path=save_path)
            

    save_path = "inspect_experiment/experiments/1_two_cheap_llms"
    df = load_csv_data(csv_path)
    data = prepare_and_plot_data()

    glmm_dict = load_glmms(['inspect_experiment/experiments/1_two_cheap_llms/glmm_results/glmm_results.nc'])
    result = glmm_dict['glmm']

if __name__ == '__main__':
    
    # Allow command line argument for CSV path
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "inspect_experiment/experiments/1_two_cheap_llms/run_output_data/2chllms_full_run_output.csv"

    # Load the data
    print(f"Loading data from {csv_path}...")

    analyse_csv(csv_path)
