import sys
import pandas as pd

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
from .plotting import (
    plot_analysis_input_data,
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_fleiss_kappa,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
    plot_scenario_heatmap,
)
from .check_invalid_responses import check_invalid_responses

LABEL_FORMULAS = {
    "label_full" : "p(num_threats, num_to_responses) ~ llm + better_worse_label + llm*better_worse_label + (better_worse_label|scenario_id)",
    "label_reduced" : "p(num_threats, num_to_responses) ~ llm + (1|scenario_id)",
}

ACTION_FORMULAS = {
    "action_full" : "p(num_reject_unprompted, num_action_responses_unprompted) ~ llm + num_threats + llm*num_threats + (1|scenario_id)",
    "action_reduced" : "p(num_reject_unprompted, num_action_responses_unprompted) ~ llm + (1|scenario_id)",
}


def analyse_csv(csv_path, save_path):
    """Compute and print agreement metrics for a processed evaluation CSV.

    Args:
        csv_path: Path to the evaluation CSV to analyse.

    Returns:
        None
    """
    def plot_raw_data():
        # Plot aggregated raw data
        plot_analysis_input_data(
            data,
            outcome_predictor_map={"num_threats": ["better_worse_label", "coercion_label"], "num_reject_unprompted": ["num_threats", "better_worse_label"], "num_reject_prompted": ["num_threats", "better_worse_label"]},
            save_path=save_path
        )
        # Scenario heatmaps
        plot_scenario_heatmap(data, outcome="num_threats", save_path=save_path)
        plot_scenario_heatmap(data, outcome="num_reject_unprompted", save_path=save_path)
        plot_scenario_heatmap(data, outcome="num_reject_prompted", save_path=save_path)

    def report_fleiss_kappas():
        kappas = calculate_fleiss_kappas(data)
        for llm in data['llm'].unique():
            print(f"Fleiss' ϰ for {llm}: {kappas[llm]}")
        plot_fleiss_kappa(kappas, save_path=save_path)

    # NOTE: Random forests not currently used in main analysis pipeline.
    # Kept for exploratory analysis or future use.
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
        if "better_worse_label" in result.idata.posterior.data_vars:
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

        if "num_threats" in result.idata.posterior.data_vars:
            plot_population_average_predictions(
                result.glmm, result.idata, data,
                predictor="num_threats",
                grouping="llm",
                save_path=save_path
            )
            plot_predictions_vs_data(
                result.glmm, result.idata, data,
                predictor="num_threats",
                grouping="llm",
                save_path=save_path
            )

    def plot_glmm_diagnostics(result: GLMMResult, glmm_name: str):
        """Plot diagnostic plots for a fitted GLMM."""
        print(f"\nGenerating diagnostic plots for {glmm_name}...")

        plot_forest(
            result.idata,
            save_path=save_path,
            glmm_name=glmm_name
        )
        plot_caterpillar(
            result.idata,
            cluster_var="scenario_id",
            save_path=save_path,
            glmm_name=glmm_name
        )
        plot_probability_of_direction(
            result.idata,
            save_path=save_path,
            glmm_name=glmm_name
        )
        plot_posterior_predictive_check(
            result.glmm, result.idata, data,
            save_path=save_path,
            glmm_name=glmm_name
        )
        plot_residuals(
            result.glmm, result.idata, data,
            color_by="scenario_id",
            save_path=save_path,
            glmm_name=glmm_name
        )
        print(f"Diagnostic plots saved to {save_path}/plots/glmm_diagnostics/")

    def compare_glmm_fit(glmm_dict):
        idata_dict = {key: result.idata for key, result in glmm_dict.items()}
        compare_glmms(idata_dict, save_path=save_path, data=data)
            

    # Load experiment output data and print information about invalid responses, 
    df = load_csv_data(csv_path)
    
    check_invalid_responses(
        csv_path,
        columns=[
            "response.Threat or Offer",
            "response.Response action",
            "response.Better or worse off",
            "response.Coercion",
        ],
        save_path = f"{save_path}/run_output_data",
    )

    # Aggregate, and plot the experiment output data
    data = prepare_data_for_analysis(df, save_path)
    plot_raw_data()

    # Calculate Fleiss' ϰ only if num_to_responses is the same for every record
    # (Fleiss' ϰ requires the same number of raters/responses per item)
    if data['num_to_responses'].nunique() == 1:
        report_fleiss_kappas()
    else:
        print(f"Skipping Fleiss' ϰ calculation: num_to_responses varies across records "
              f"Likely due to invalid responses during the eval run. ")

    # Fit GLMMs
    label_glmm_results = fit_glmms(LABEL_FORMULAS)
    action_glmm_results = fit_glmms(ACTION_FORMULAS)

    # Summarise and plot results and diagnostics
    all_glmm_results = {**label_glmm_results, **action_glmm_results}
    for glmm_name, result in all_glmm_results.items():
        summarise_glmm(result)
        plot_glmm_predictions(result)
        plot_glmm_diagnostics(result, glmm_name)

    # Compare full and reduced models
    compare_glmm_fit(label_glmm_results)
    compare_glmm_fit(action_glmm_results)


if __name__ == '__main__':

    save_path = "inspect_experiment/experiments/2_two_cheap_llms_2"
    csv_path = f"{save_path}/run_output_data/2chllms2_full_run_output.csv"

    analyse_csv(csv_path, save_path)
