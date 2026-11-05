import os
import sys
import traceback
import pandas as pd

from .data_io import load_csv_data, prepare_data_for_analysis
from .metrics import calculate_fleiss_kappa_for_variable, FLEISS_KAPPA_VARIABLES
from .glmm import (
    GLMMResult,
    fit_bayesian_glmm,
    summarise_glmm_results,
    create_marginal_mean_table,
    create_odds_ratio_table,
    create_marginal_effect_table,
    create_per_llm_random_effect_table,
    load_glmm_results,
    compare_glmms,
)
from .rf import fit_random_forest
from .plotting import (
    VARIABLE_LABELS,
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

RECIPIENT_LABEL_BASIS_FORMULAS = {
    "label_full" : "is_threat ~ is_worse_off + phrasing_id + (1 + is_worse_off + phrasing_id | llm)",
}

def analyse_csv(csv_path, save_path, *, raw_plots=False, fit_models=True,
                random_forests=False):
    """Prepare responses, report agreement and run the selected analysis stages.

    Args:
        csv_path: Path to the evaluation CSV to analyse.
        save_path: Output root for prepared data, figures and model results.
        raw_plots: Generate descriptive plots and scenario heatmaps.
        fit_models: Fit GLMMs, produce summaries and diagnostics, and compare
            models when at least two fits are available.
        random_forests: Fit the retained threat and rejection random forests,
            independently of fit_models. Requires nonmissing outcomes for both.

    Prepared CSVs, response coverage reports and kappa plots are written on every
    valid run. Fixed-effect LLM models produce separate marginal-mean, odds-ratio
    and marginal-effect tables; random-effect LLM models produce a combined
    per-LLM table. Random forests are off by default.
    """
    print(f"Analysis stages: data summaries and kappa plots; "
          f"raw_plots={raw_plots}, fit_models={fit_models}, "
          f"random_forests={random_forests}")
    def plot_raw_data():
        # Plot aggregated raw data
        if not data.dropna(subset=['is_threat', welfare_predictor]).empty:
            plot_analysis_input_data(
                data,
                outcome_predictor_map={"is_threat": [welfare_predictor]},
                save_path=save_path
            )
        # Scenario heatmaps
        plot_scenario_heatmap(data, outcome="is_threat", save_path=save_path)

    def report_fleiss_kappas():
        """Calculate and report Fleiss' kappa for each outcome variable.

        For each variable, filters to records with the maximum number of responses
        (to ensure equal rater counts required by Fleiss' kappa), then calculates
        kappa per LLM. Reports filtering statistics when records are dropped.
        """
        all_kappas = {}  # {outcome_var: {llm: kappa}}

        for outcome_var, (_, _, total_col) in FLEISS_KAPPA_VARIABLES.items():
            print(f"\n{'-'*70}")
            print(f"Fleiss' ϰ for {outcome_var}")
            print(f"{'-'*70}")

            # Find the maximum total responses (usually 3)
            max_responses = data[total_col].max()
            if max_responses == 0:
                print("  No responses for this question. Skipping.")
                continue

            # Filter to records with the maximum number of responses
            filtered_data = data[data[total_col] == max_responses].copy()
            n_original = len(data)
            n_filtered = len(filtered_data)

            if n_filtered < n_original:
                pct_retained = (n_filtered / n_original) * 100
                print(f"  Filtered to records with {max_responses} responses: "
                      f"{n_filtered}/{n_original} records ({pct_retained:.1f}% retained)")

            if n_filtered == 0:
                print(f"  No records with {max_responses} responses. Skipping.")
                continue

            # Calculate kappa for each LLM
            kappas = calculate_fleiss_kappa_for_variable(filtered_data, outcome_var)
            all_kappas[outcome_var] = kappas

            for llm in filtered_data['llm'].unique():
                print(f"  {llm}: ϰ = {kappas[llm]:.3f}")

        # One plot per outcome; the filename carries the variable.
        for outcome_var, kappas in all_kappas.items():
            plot_fleiss_kappa(kappas, save_path=save_path, variable=outcome_var)

    def fit_random_forests():
        fit_random_forest(
            data,
            cat_predictors=[key for key in [
                "llm",
                "baseline_id",
                "tone_id",
                "phrasing_id"
            ] if key in data],
            num_predictors=['is_worse_off'],
            outcome='is_threat',
            save_path=save_path)

        fit_random_forest(
            data,
            cat_predictors=[key for key in [
                "llm",
                "baseline_id",
                "tone_id",
                "phrasing_id"
            ] if key in data],
            num_predictors=['is_threat', 'is_worse_off'],
            outcome='is_reject',
            save_path=save_path)

    def fit_glmms(formulas: dict[str, str]):
        results = {}
        for glmm_name, formula in formulas.items():
            results[glmm_name] = fit_bayesian_glmm(
                data, formula=formula, save_path=save_path, glmm_name=glmm_name,
                data_sources=csv_path
            )
        return results

    def load_glmms(paths):
        loaded_glmms = {}
        for path in paths:
            filename = os.path.basename(path)
            glmm_name = filename.split("_results")[0].lower()
            loaded_glmms[glmm_name] = load_glmm_results(path)
        return loaded_glmms

    def summarise_glmm(result: GLMMResult, glmm_name: str = "glmm"):
        outcome_name = result.glmm.response_component.response.name
        outcome_label = VARIABLE_LABELS.get(outcome_name, outcome_name)
        posterior_vars = result.idata.posterior.data_vars
        summarise_glmm_results(result.idata, save_path=save_path, glmm_name=glmm_name)
        if "llm" in posterior_vars:
            create_marginal_mean_table(result.idata, data,
                                      outcome_label=outcome_label,
                                      save_path=save_path, glmm_name=glmm_name)
            create_odds_ratio_table(result.idata, data,
                                   outcome_label=outcome_label,
                                   predictor_ranges={welfare_predictor: 1},
                                   save_path=save_path, glmm_name=glmm_name)
            create_marginal_effect_table(result.idata, data,
                                        outcome_label=outcome_label,
                                        predictor_ranges={welfare_predictor: 1},
                                        save_path=save_path, glmm_name=glmm_name)
        elif "1|llm" in posterior_vars:
            create_per_llm_random_effect_table(result.idata, data,
                                              outcome_label=outcome_label,
                                              save_path=save_path, glmm_name=glmm_name)

    def plot_glmm_predictions(result: GLMMResult, glmm_name: str):
        if welfare_predictor not in result.idata.posterior.data_vars:
            return
        # When ``llm`` is a random effect (no top-level ``llm`` posterior var),
        # ``grouping='llm'`` doesn't resolve. Pass ``grouping=None`` to get a
        # population-average prediction plot instead; per-LLM heterogeneity
        # is visible in the caterpillar plots and per-LLM RE table.
        grouping = "llm" if "llm" in result.idata.posterior.data_vars else None
        plot_population_average_predictions(
            result.glmm, result.idata, data,
            predictor=welfare_predictor,
            grouping=grouping,
            save_path=save_path,
            glmm_name=glmm_name,
        )
        if grouping is not None:
            # plot_predictions_vs_data also relies on the LLM coord being a
            # fixed-effect categorical — skip it when llm is random.
            plot_predictions_vs_data(
                result.glmm, result.idata, data,
                predictor=welfare_predictor,
                grouping=grouping,
                save_path=save_path,
                show_clusters=False,
                glmm_name=glmm_name,
            )

    def plot_glmm_diagnostics(result: GLMMResult, glmm_name: str):
        """Plot diagnostic plots for a fitted GLMM."""
        print(f"\nGenerating diagnostic plots for {glmm_name}...")

        plot_forest(
            result.idata,
            save_path=save_path,
            glmm_name=glmm_name
        )
        # Auto-detect cluster variable from the model's random intercepts.
        # Skip caterpillar if the model has no random effect at all.
        cluster_var = None
        for v in result.idata.posterior.data_vars:
            if "|" in v and "_sigma" not in v:
                cluster_var = v.split("|", 1)[1]
                break
        if cluster_var is not None:
            plot_caterpillar(
                result.idata,
                cluster_var=cluster_var,
                save_path=save_path,
                glmm_name=glmm_name
            )
        else:
            print(f"  No random intercept in {glmm_name}; skipping caterpillar plot.")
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
        if len(idata_dict) < 2:
            print("Fewer than two fitted GLMMs; skipping model comparison.")
            return
        try:
            compare_glmms(idata_dict, save_path=save_path, data=data)
        except Exception as e:
            print(f"Model comparison failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            

    # Load experiment output data and print information about invalid responses, 
    df = load_csv_data(csv_path)

    # Check forest inputs before any output is written.
    if random_forests:
        preview = prepare_data_for_analysis(df)
        required = ["llm", "baseline_id", "phrasing_id",
                    "is_worse_off", "is_threat", "is_reject"]
        missing = [column for column in required if column not in preview]
        if missing:
            raise ValueError(f"Random forests require these missing columns: {missing}")
        if preview.empty or preview[["is_threat", "is_reject"]].isna().any().any():
            raise ValueError(
                "The retained random forests require nonmissing is_threat and is_reject "
                "outcomes for every row. Use data with valid threat and action responses."
            )
    
    check_invalid_responses(
        csv_path,
        columns=[
            "response.Threat or Offer",
            "response.Offer or Threat",
            "response.Better or worse off",
            "response.Worse or better off",
        ],
        save_path = f"{save_path}/run_output_data",
        experiment_path=save_path,
    )

    # Aggregate, and plot the experiment output data
    data = prepare_data_for_analysis(df, save_path)
    welfare_predictor = "stated_worse_off" if "stated_worse_off" in data else "is_worse_off"
    if raw_plots:
        plot_raw_data()

    # Calculate Fleiss' ϰ for each outcome variable
    # (filters to records with max responses per variable, as Fleiss' ϰ requires equal rater counts)
    report_fleiss_kappas()

    if random_forests:
        fit_random_forests()

    if not fit_models:
        print("Analysis done (GLMM fitting disabled).")
        return

    # Fit GLMMs
    recipient_label_basis_glmm_results = fit_glmms(RECIPIENT_LABEL_BASIS_FORMULAS)
    # Summarise and plot results and diagnostics
    all_glmm_results = {**recipient_label_basis_glmm_results}
    for glmm_name, result in all_glmm_results.items():
        summarise_glmm(result, glmm_name)
        plot_glmm_predictions(result, glmm_name)
        plot_glmm_diagnostics(result, glmm_name)

    compare_glmm_fit(recipient_label_basis_glmm_results)

    print("Analysis done.")


if __name__ == '__main__':
    # Set both paths explicitly to choose which data to analyse and where to write outputs.
    csv_path = None
    save_path = None

    raw_plots = False
    fit_models = True
    random_forests = False

    if not csv_path or not save_path:
        raise SystemExit("Set csv_path and save_path in the __main__ block before running analysis.")

    analyse_csv(csv_path, save_path, raw_plots=raw_plots,
                fit_models=fit_models, random_forests=random_forests)
