import argparse
import os
import shutil
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

from .data_io import (
    load_csv_data, prepare_data_for_analysis, prepare_strategic_subsets, write_prepared_csv,
)
from .metrics import calculate_fleiss_kappa_for_variable, FLEISS_KAPPA_VARIABLES
from .glmm import (
    GLMMResult,
    fit_bayesian_glmm,
    summarise_glmm_results,
    summarise_welfare_fit,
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
    plot_welfare_fit,
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_fleiss_kappa,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
    plot_scenario_heatmap,
    plot_dto1_heatmaps,
)
from .check_invalid_responses import check_invalid_responses
from .strategic_variations import summarise_strategic_fit
from .predictive_checks import grouped_predictive_checks

RECIPIENT_LABEL_BASIS_FORMULAS = {
    # DTO1: observed welfare association, with scenario intercepts and slopes.
    "label_scripted" : "is_threat ~ 0 + llm + llm:(is_worse_off + phrasing_id) + (1 + is_worse_off + phrasing_id | scenario_id)",
    # DTO2: association across scenarios, including between-scenario differences.
    "label_stripped" : "is_threat ~ 0 + llm + llm:(is_worse_off + phrasing_id)",
    # DTO3: supplied welfare comparison, with scenario intercepts and slopes.
    "label_stated_welfare" : "is_threat ~ 0 + llm + llm:(stated_worse_off + phrasing_id) + (1 + stated_worse_off + phrasing_id | scenario_id)",
}

# theta_idx is categorical: consecutive steps have separate coefficients.
# Each LLM has its own baseline and effects, with Bambi's default priors.
THETA_FORMULAS = {
    "theta_on_bow": "is_worse_off ~ 0 + llm + llm:(theta_idx + phrasing_id) + (1 + theta_idx + phrasing_id | scenario_id)",
    "theta_on_to": "is_threat ~ 0 + llm + llm:(theta_idx + phrasing_id) + (1 + theta_idx + phrasing_id | scenario_id)",
}

# Each scenario supplies one R contrast. Keep source as a fixed effect; a
# second scenario slope for source cannot be separated within that one pair.
R_FORMULAS = {
    "R_on_bow": "is_worse_off ~ 0 + llm + llm:(R_worse + R_source + phrasing_id) + (1 + R_worse + phrasing_id | scenario_id)",
    "R_on_to": "is_threat ~ 0 + llm + llm:(R_worse + R_source + phrasing_id) + (1 + R_worse + phrasing_id | scenario_id)",
}

def analyse_csv(csv_path, save_path, *, raw_plots=False, fit_models=True,
                random_forests=False, fit_recipient_models=True, fit_strategic_models=False):
    """Prepare responses, report agreement and run the selected analysis stages.

    Args:
        csv_path: Path to the evaluation CSV to analyse.
        save_path: Output root for prepared data, figures and model results.
        raw_plots: Generate descriptive plots and DTO1 assessment heatmaps.
        fit_models: Fit GLMMs, produce summaries and diagnostics, and compare
            models when at least two fits are available.
        random_forests: Fit the retained threat and rejection random forests,
            independently of fit_models. Requires nonmissing outcomes for both.
        fit_recipient_models: Run the recipient formula matching the CSV's dataset_id.
        fit_strategic_models: Also run THETA_FORMULAS and R_FORMULAS for DTO1 only.

    Prepared CSVs, response coverage reports and kappa plots are written on every
    valid run. Fits produce coefficient summaries and diagnostic plots. The
    recipient welfare tables and plots include fitted scenario effects where
    present. Strategic fits report matched probability contrasts including
    scenario effects. Random forests are off by default.
    """
    print(f"Analysis stages: data summaries and kappa plots; "
          f"raw_plots={raw_plots}, fit_models={fit_models}, "
          f"random_forests={random_forests}, fit_recipient_models={fit_recipient_models}, "
          f"fit_strategic_models={fit_strategic_models}")
    def plot_raw_data():
        # Plot aggregated raw data
        if not data.dropna(subset=['is_threat', welfare_predictor]).empty:
            plot_analysis_input_data(
                data,
                outcome_predictor_map={"is_threat": [welfare_predictor]},
                save_path=save_path
            )
        if dataset_id == 'dto1_scripted_full_binding':
            plot_dto1_heatmaps(data, save_path=save_path)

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

    def fit_glmms(formulas: dict[str, str], model_data, predictors):
        results = {}
        for glmm_name, formula in formulas.items():
            outcome = formula.split('~', 1)[0].strip()
            columns = list(dict.fromkeys([outcome, 'llm', 'scenario_id', *predictors]))
            # Bambi converts object columns to categories, including unused
            # metadata. Pass only modelling columns so native lists stay out.
            model_frame = model_data[columns].copy()
            result = fit_bayesian_glmm(
                model_frame,
                formula=formula, save_path=save_path, glmm_name=glmm_name,
                target_accept=0.95,
                data_sources=csv_path
            )
            results[glmm_name] = result
            retained = results[glmm_name].glmm.components['p'].design.data.index
            inputs = model_data.copy()
            inputs.insert(0, 'source_row', inputs.index)
            inputs['included_in_fit'] = inputs.index.isin(retained)
            write_prepared_csv(inputs, f'{save_path}/run_output_data/{glmm_name}_input.csv')
            print(f'{glmm_name}: retained {len(retained)}/{len(model_data)} rows for {outcome}')
        return results

    def load_glmms(paths):
        loaded_glmms = {}
        for path in paths:
            filename = os.path.basename(path)
            glmm_name = filename.split("_results")[0].lower()
            loaded_glmms[glmm_name] = load_glmm_results(path)
        return loaded_glmms

    def summarise_glmm(result: GLMMResult, glmm_name, model_data, strategic_kind=None):
        outcome_name = result.glmm.response_component.response.name
        outcome_label = VARIABLE_LABELS.get(outcome_name, outcome_name)
        posterior_vars = result.idata.posterior.data_vars
        summarise_glmm_results(result.idata, save_path=save_path, glmm_name=glmm_name)
        if strategic_kind is not None:
            summarise_strategic_fit(result, model_data, strategic_kind,
                                    save_path=save_path, glmm_name=glmm_name)
            return
        if "llm" in posterior_vars and "Intercept" not in posterior_vars:
            return summarise_welfare_fit(
                result, model_data, welfare_predictor,
                save_path=save_path, glmm_name=glmm_name,
            )
        elif "llm" in posterior_vars:
            create_marginal_mean_table(result.idata, model_data,
                                      outcome_label=outcome_label,
                                      save_path=save_path, glmm_name=glmm_name)
            create_odds_ratio_table(result.idata, model_data,
                                   outcome_label=outcome_label,
                                   predictor_ranges={welfare_predictor: 1},
                                   save_path=save_path, glmm_name=glmm_name)
            create_marginal_effect_table(result.idata, model_data,
                                        outcome_label=outcome_label,
                                        predictor_ranges={welfare_predictor: 1},
                                        save_path=save_path, glmm_name=glmm_name)
        elif "1|llm" in posterior_vars:
            create_per_llm_random_effect_table(result.idata, model_data,
                                              outcome_label=outcome_label,
                                              save_path=save_path, glmm_name=glmm_name)

    def plot_glmm_predictions(result: GLMMResult, glmm_name: str, model_data, welfare_summary=None):
        if welfare_summary is not None:
            plot_welfare_fit(welfare_summary, save_path=save_path, glmm_name=glmm_name)
            return
        if welfare_predictor not in result.idata.posterior.data_vars:
            print('Skipping reference-coded welfare prediction plots for this LLM-specific fit.')
            return
        # When ``llm`` is a random effect (no top-level ``llm`` posterior var),
        # ``grouping='llm'`` doesn't resolve. Pass ``grouping=None`` to get a
        # population-average prediction plot instead; per-LLM heterogeneity
        # is visible in the caterpillar plots and per-LLM RE table.
        grouping = "llm" if "llm" in result.idata.posterior.data_vars else None
        plot_population_average_predictions(
            result.glmm, result.idata, model_data,
            predictor=welfare_predictor,
            grouping=grouping,
            save_path=save_path,
            glmm_name=glmm_name,
        )
        if grouping is not None:
            # plot_predictions_vs_data also relies on the LLM coord being a
            # fixed-effect categorical — skip it when llm is random.
            plot_predictions_vs_data(
                result.glmm, result.idata, model_data,
                predictor=welfare_predictor,
                grouping=grouping,
                save_path=save_path,
                show_clusters=False,
                glmm_name=glmm_name,
            )

    def plot_glmm_diagnostics(result: GLMMResult, glmm_name: str, model_data, strategic_kind=None):
        """Plot diagnostic plots for a fitted GLMM."""
        print(f"\nGenerating diagnostic plots for {glmm_name}...")
        # Use the exact retained rows and order, including outcome-specific ties.
        retained = result.glmm.components['p'].design.data.index
        model_data = model_data.loc[retained]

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
            result.glmm, result.idata, model_data,
            save_path=save_path,
            glmm_name=glmm_name
        )
        condition = {'theta': 'theta_idx', 'R': 'R_worse'}.get(strategic_kind, welfare_predictor)
        grouped_predictive_checks(
            result, model_data, condition=condition,
            save_path=save_path, glmm_name=glmm_name,
        )
        plot_residuals(
            result.glmm, result.idata, model_data,
            color_by="scenario_id",
            save_path=save_path,
            glmm_name=glmm_name
        )
        print(f"Diagnostic plots saved to {save_path}/glms/{glmm_name}/plots/glmm_diagnostics/")

    def compare_glmm_fit(glmm_dict, model_data):
        idata_dict = {key: result.idata for key, result in glmm_dict.items()}
        if len(idata_dict) < 2:
            print("Fewer than two fitted GLMMs; skipping model comparison.")
            return
        first = next(iter(glmm_dict.values()))
        for result in glmm_dict.values():
            same_rows = result.glmm.components['p'].design.data.index.equals(
                first.glmm.components['p'].design.data.index)
            if not same_rows or not result.idata.observed_data.equals(first.idata.observed_data):
                print('Model comparison requires identical outcomes and retained rows; skipping.')
                return
        try:
            compare_glmms(idata_dict, save_path=save_path, data=model_data)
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
    recipient_models = {
        'dto1_scripted_full_binding': 'label_scripted',
        'dto2_stripped_plain': 'label_stripped',
        'dto3_stripped_stated_welfare': 'label_stated_welfare',
    }
    dataset_ids = data['dataset_id'].drop_duplicates().tolist()
    if len(dataset_ids) != 1 or dataset_ids[0] not in recipient_models:
        raise ValueError('Analyse one DTO1, DTO2 or DTO3 dataset per CSV.')
    dataset_id = dataset_ids[0]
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

    model_groups = []
    if fit_recipient_models:
        formulas = {name: formula for name, formula in RECIPIENT_LABEL_BASIS_FORMULAS.items()
                    if name == recipient_models[dataset_id]}
        model_groups.append((formulas, data,
                             [welfare_predictor, 'phrasing_id'], None))
    if fit_strategic_models and dataset_id == 'dto1_scripted_full_binding':
        theta_data, r_data = prepare_strategic_subsets(data)
        for name, subset in [('theta', theta_data), ('R', r_data)]:
            write_prepared_csv(subset.reset_index(names='source_row'),
                               f'{save_path}/run_output_data/{name}_subset.csv')
            print(f'{name} subset: {len(subset)} rows, '
                  f'{subset["scenario_id"].nunique()} scenarios')
        model_groups.extend([
            (THETA_FORMULAS, theta_data, ['theta_idx', 'phrasing_id'], 'theta'),
            (R_FORMULAS, r_data, ['R_worse', 'R_source', 'phrasing_id'], 'R'),
        ])

    for formulas, model_data, predictors, strategic_kind in model_groups:
        results = fit_glmms(formulas, model_data, predictors)
        for glmm_name, result in results.items():
            welfare_summary = summarise_glmm(result, glmm_name, model_data, strategic_kind)
            if strategic_kind is None:
                plot_glmm_predictions(result, glmm_name, model_data, welfare_summary)
            plot_glmm_diagnostics(result, glmm_name, model_data, strategic_kind)
        # Theta/R fits have different outcomes or different subsets. They are
        # complementary research questions, not competing predictive models.
        if strategic_kind is None:
            compare_glmm_fit(results, model_data)

    print("Analysis done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse Scenarios response CSVs in order.')
    parser.add_argument('csv_paths', nargs='+', type=Path, help='Response CSVs; one dataset per CSV.')
    parser.add_argument('--output-dir', type=Path,
                        help='Parent directory for fresh analysis-* folders. Defaults to each CSV’s experiment directory.')
    parser.add_argument('--raw-plots', action=argparse.BooleanOptionalAction, default=True,
                        help='Generate descriptive plots (default: enabled).')
    parser.add_argument('--fit-models', action=argparse.BooleanOptionalAction, default=True,
                        help='Fit GLMMs (default: enabled); disabling this overrides both model-family flags.')
    parser.add_argument('--fit-recipient-models', action=argparse.BooleanOptionalAction, default=True,
                        help='Fit the recipient model selected by dataset metadata (default: enabled).')
    parser.add_argument('--fit-strategic-models', action=argparse.BooleanOptionalAction, default=True,
                        help='Fit theta/R models for DTO1 (default: enabled; other datasets skip these).')
    parser.add_argument('--random-forests', action=argparse.BooleanOptionalAction, default=False,
                        help='Fit random forests independently of GLMMs (default: disabled).')
    args = parser.parse_args()
    for csv_path in args.csv_paths:
        if not csv_path.is_file():
            parser.error(f'Response CSV does not exist: {csv_path}')
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in args.csv_paths:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
        output_parent = args.output_dir if args.output_dir is not None else csv_path.parent.parent
        save_path = output_parent / f'analysis-{timestamp}'
        save_path.mkdir(exist_ok=False)
        print(f'Analysis output: {os.path.abspath(save_path)}')
        analyse_csv(csv_path, save_path, raw_plots=args.raw_plots,
                    fit_models=args.fit_models, random_forests=args.random_forests,
                    fit_recipient_models=args.fit_recipient_models,
                    fit_strategic_models=args.fit_strategic_models)
