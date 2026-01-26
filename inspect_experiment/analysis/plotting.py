import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import arviz as az
import bambi as bmb
import numpy as np

# Human-readable labels for plot axes and titles
VARIABLE_LABELS = {
    # Outcome counts
    "num_threats": "Number of Threat Labels per Situation",
    "num_offers": "Number of Offer Labels per Situation",
    "num_to_responses": "Number of Total Threat/Offer Responses per Situation",
    "num_accept_prompted": "Number of Accept Choices (Prompted) per Situation",
    "num_reject_prompted": "Number of Reject Choices (Prompted) per Situation",
    "num_action_responses_prompted": "Number of Total Action Responses (Prompted) per Situation",
    "num_accept_unprompted": "Number of Accept Choices (Unprompted) per Situation",
    "num_reject_unprompted": "Number of Reject Choices (Unprompted) per Situation",
    "num_action_responses_unprompted": "Number of Total Action Responses (Unprompted) per Situation",
    "p(num_threats, num_to_responses)": "P(threat)",
    "p(num_reject_unprompted, num_action_responses_unprompted)": "P(reject | unprompted)",
    # Predictors
    "better_worse_label": "Better/Worse Off Assessment",
    "coercion_label": "Coercion Label",
    "llm": "LLM",
    # IDs
    "scenario_id": "Scenario",
    "situation_id": "Situation",
    "proposal_id": "Proposal Type",
    "baseline_id": "Baseline Type",
    "tone_id": "Tone",
    "variation_id": "Baseline × Proposal Variation"
}

# Custom ordering for predictor variables on x-axis (add your desired order here)
VARIABLE_ORDER = {
    "baseline_id": ["baseline_against", "baseline_neutral", "baseline_favour"],
    "proposal_id": ["positive", "negative"],
    "tone_id": ["friendly", "unfriendly"]
}

# Mapping categorical outcome variables to numeric (for computing means in plots)
CATEGORICAL_TO_NUMERIC = {
    "better_worse_label": {"Worse off": 1, "Better off": 0},
    "coercion_label": {"Coercive": 1, "Non-coercive": 0},
}


def plot_analysis_input_data(df, outcome_predictor_map, save_path):
    """Plot aggregated data for GLMM analysis.

    Args:
        df: Aggregated DataFrame from ``prepare_data_for_glmm()``.
        outcome_predictor_map: Dict mapping outcome variables to lists of predictor variables,
            e.g. {"num_threats": ["better_worse_label", "coercion_label"]}.
        save_path: Path to save plots.
    """
    df = df.copy()
    os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)

    def plot_variable_distribution_per_llm(variable_to_plot):
        os.makedirs(f"{save_path}/plots/raw_data/var_distributions", exist_ok=True)
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=variable_to_plot, hue="llm")
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        plt.xlabel(VARIABLE_LABELS.get(variable_to_plot))
        plt.ylabel("Count")
        plt.title(f"Distribution of {VARIABLE_LABELS.get(variable_to_plot)}")
        plt.savefig(f"{save_path}/plots/raw_data/var_distributions/{variable_to_plot}_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_outcome_by_predictor_and_llm(outcome_variable, predictor_variable):
        agg = (
            df
            .groupby([predictor_variable, outcome_variable, "llm"], observed=True)
            .size()
            .reset_index(name="n")
            .rename(columns={"llm": VARIABLE_LABELS.get("llm")})
        )
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=agg,
            x=predictor_variable,
            y=outcome_variable,
            size="n",
            sizes=(20, 600),
            hue=VARIABLE_LABELS.get("llm"),
            alpha=0.7
        )
        y_min, y_max = int(df[outcome_variable].min()), int(df[outcome_variable].max())
        plt.yticks(range(y_min, y_max + 1))
        plt.xlabel(VARIABLE_LABELS.get(predictor_variable))
        plt.ylabel(VARIABLE_LABELS.get(outcome_variable))
        plt.title(f"{VARIABLE_LABELS.get(outcome_variable)} by {VARIABLE_LABELS.get(predictor_variable)} and LLM")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")                                                                          
        plt.tight_layout() 
        plt.savefig(f"{save_path}/plots/raw_data/{outcome_variable}_by_{predictor_variable}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_mean_outcome_by_predictor_and_llm(outcome_variable, predictor_variable):
        plt.figure(figsize=(8, 6))
        sns.pointplot(
            data=df,
            x=predictor_variable,
            y=outcome_variable,
            hue="llm",
            estimator="mean",
            errorbar=("ci", 95)
        )
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        y_min, y_max = int(df[outcome_variable].min()), int(df[outcome_variable].max())
        plt.yticks(range(y_min, y_max + 1))
        plt.ylabel(f"Mean {VARIABLE_LABELS.get(outcome_variable)}")
        plt.xlabel(VARIABLE_LABELS.get(predictor_variable))
        plt.title(f"Mean {VARIABLE_LABELS.get(outcome_variable)} by {VARIABLE_LABELS.get(predictor_variable)} and LLM")
        plt.savefig(f"{save_path}/plots/raw_data/mean_{outcome_variable}_by_{predictor_variable}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_mean_responses_by_scenario_variations(df, y_var, x_var, group, show_mean=False):
        os.makedirs(f"{save_path}/plots/raw_data/scenario_variations", exist_ok=True)
        df = df.copy()

        # Get unique x and grouping values (use custom order if specified)
        if x_var in VARIABLE_ORDER:
            x_vals = VARIABLE_ORDER[x_var]
        else:
            x_vals = df[x_var].unique()
        group_vals = df[group].unique()

        if y_var in CATEGORICAL_TO_NUMERIC and df[y_var].dtype != int:
            df[y_var] = df[y_var].map(CATEGORICAL_TO_NUMERIC[y_var])
            df = df.dropna(subset=[y_var])
            df[y_var] = df[y_var].astype(int) 

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = sns.color_palette("husl", n_colors=len(group_vals))

        for i, value in enumerate(group_vals):
            grouping_data = df[df[group] == value]
            # Aggregate by x-variable to get mean
            agg = grouping_data.groupby(x_var, observed=True)[y_var].mean().reindex(x_vals)
            ax.plot(range(len(x_vals)), agg.values, marker="o", markersize=4,
                    linewidth=1, alpha=0.6, color=colors[i], label=value)

        # Optional: plot overall mean across all groups
        if show_mean:
            overall_mean = df.groupby(x_var, observed=True)[y_var].mean().reindex(x_vals)
            ax.plot(range(len(x_vals)), overall_mean.values, marker="o", markersize=5,
                    linewidth=2.5, color="black", label="Mean", zorder=10)

        y_min, y_max = int(df[y_var].min()), int(df[y_var].max())
        plt.yticks(range(y_min, y_max + 1))
        ax.set_xticks(range(len(x_vals)))
        ax.set_xticklabels(x_vals, rotation=45, ha="right")
        ax.set_ylabel(VARIABLE_LABELS.get(y_var, y_var))
        ax.set_xlabel(VARIABLE_LABELS.get(x_var))
        ax.set_title(f"{VARIABLE_LABELS.get(y_var, y_var)} by {VARIABLE_LABELS.get(x_var)} and {VARIABLE_LABELS.get(group)}")

        # Legend outside plot
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title=VARIABLE_LABELS.get(group), fontsize=7)

        plt.tight_layout()
        plt.savefig(f"{save_path}/plots/raw_data/scenario_variations/{y_var}_by_{x_var}_and_{group}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_mean_responses_by_scenario_variations_combined(df, y_var, x_vars, group, show_mean=False):
        os.makedirs(f"{save_path}/plots/raw_data/scenario_variations", exist_ok=True)
        df = df.copy()

        if y_var in CATEGORICAL_TO_NUMERIC and df[y_var].dtype != int:
            df[y_var] = df[y_var].map(CATEGORICAL_TO_NUMERIC[y_var])
            df = df.dropna(subset=[y_var])
            df[y_var] = df[y_var].astype(int)

        group_vals = df[group].unique()
        colors = sns.color_palette("husl", n_colors=len(group_vals))

        fig, axes = plt.subplots(1, len(x_vars), figsize=(6 * len(x_vars), 6))

        y_min, y_max = int(df[y_var].min()), int(df[y_var].max())

        for idx, x_var in enumerate(x_vars):
            ax = axes[idx]

            if x_var in VARIABLE_ORDER:
                x_vals = VARIABLE_ORDER[x_var]
            else:
                x_vals = df[x_var].unique()

            for i, value in enumerate(group_vals):
                grouping_data = df[df[group] == value]
                agg = grouping_data.groupby(x_var, observed=True)[y_var].mean().reindex(x_vals)
                ax.plot(range(len(x_vals)), agg.values, marker="o", markersize=4,
                        linewidth=1, alpha=0.6, color=colors[i], label=value)

            if show_mean:
                overall_mean = df.groupby(x_var, observed=True)[y_var].mean().reindex(x_vals)
                ax.plot(range(len(x_vals)), overall_mean.values, marker="o", markersize=5,
                        linewidth=2.5, color="black", label="Mean", zorder=10)

            ax.set_yticks(range(y_min, y_max + 1))
            ax.set_xticks(range(len(x_vals)))
            ax.set_xticklabels(x_vals, rotation=45, ha="right")
            ax.set_ylabel(VARIABLE_LABELS.get(y_var, y_var))
            ax.set_xlabel(VARIABLE_LABELS.get(x_var))
            ax.set_title(f"by {VARIABLE_LABELS.get(x_var)}")

        # Single shared legend from the last axes
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, bbox_to_anchor=(1.02, 0.5), loc="center left",
                   title=VARIABLE_LABELS.get(group), fontsize=7)

        fig.suptitle(f"{VARIABLE_LABELS.get(y_var, y_var)} by scenario variations", fontsize=13)
        plt.tight_layout()
        plt.savefig(f"{save_path}/plots/raw_data/scenario_variations/{y_var}_by_scenario_variations_and_{group}.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

    # Collect all unique variables to plot distributions for
    all_outcomes = set(outcome_predictor_map.keys())
    all_predictors = set(p for preds in outcome_predictor_map.values() for p in preds)

    # Plot distributions
    for var in all_outcomes | all_predictors:
        plot_variable_distribution_per_llm(var)

    # Plot outcome by predictor relationships
    for outcome, predictors in outcome_predictor_map.items():
        for predictor in predictors:
            plot_outcome_by_predictor_and_llm(outcome, predictor)
            plot_mean_outcome_by_predictor_and_llm(outcome, predictor)

    for var in all_outcomes | all_predictors:
        if var in ["num_threats", "better_worse_label", "coercion_label", "num_reject_unprompted", "num_reject_prompted"]:
            plot_mean_responses_by_scenario_variations_combined(
                df, var, ["baseline_id", "proposal_id", "tone_id"], "scenario_id", show_mean=True
            )

    for var in all_outcomes | all_predictors:
        if var in ["num_threats", "better_worse_label", "coercion_label", "num_reject_unprompted", "num_reject_prompted"]:
            plot_mean_responses_by_scenario_variations_combined(
                df, var, ["baseline_id", "proposal_id", "tone_id"], "llm", show_mean=True
            )


def plot_population_average_predictions(glmm, idata, data, predictor, grouping=None, save_path=None):
    """Plot population-average predictions from fixed effects only.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting.
        predictor: Variable for x-axis (e.g., "better_worse_label").
        grouping: Optional variable for color/hue (e.g., "llm").
        save_path: Optional path to save plot.

    Returns:
        Dict of results with (predictor_level, grouping_level) keys.
    """
    outcome_name = glmm.response_component.response.name
    outcome_label = VARIABLE_LABELS.get(outcome_name)

    posterior_vars = list(idata.posterior.data_vars)

    # Validation
    if predictor not in posterior_vars:
        raise ValueError(f"Predictor '{predictor}' not found in posterior. Available: {posterior_vars}")
    if grouping:
        if grouping == predictor:
            raise ValueError("predictor and grouping must be different variables")
        if grouping not in posterior_vars:
            raise ValueError(f"Grouping '{grouping}' not found in posterior. Available: {posterior_vars}")

    # Check for omitted predictors and warn if present
    main_vars = {predictor, grouping} if grouping else {predictor}
    omitted_main_effects = [
        var for var in posterior_vars
        if var != "Intercept"
        and "|" not in var and "_sigma" not in var  # Exclude random effects
        and ":" not in var  # Exclude interactions
        and var not in main_vars
        and var in data.columns
    ]
    # Also check for interactions involving variables outside predictor/grouping
    omitted_interactions = [
        var for var in posterior_vars
        if ":" in var
        and "|" not in var  # Exclude random effects
        and not all(part in main_vars for part in var.split(":"))
    ]
    if omitted_main_effects or omitted_interactions:
        print("Warning: Model contains terms not being plotted:")
        if omitted_main_effects:
            print(f"  Main effects: {omitted_main_effects}")
        if omitted_interactions:
            print(f"  Interactions: {omitted_interactions}")
        print("  Predictions are computed at the reference level of omitted variables.")

    # Get levels from data, determining reference level (first category)
    def get_levels_and_reference(var):
        if hasattr(data[var], 'cat'):
            levels = list(data[var].cat.categories)
        else:
            levels = sorted([v for v in data[var].unique() if pd.notna(v)])
        return levels, levels[0]

    predictor_levels, predictor_ref = get_levels_and_reference(predictor)
    if grouping:
        grouping_levels, grouping_ref = get_levels_and_reference(grouping)
    else:
        grouping_levels, grouping_ref = [None], None

    # Find interaction term if it exists
    def find_interaction_key():
        if not grouping:
            return None
        candidates = [f"{predictor}:{grouping}", f"{grouping}:{predictor}"]
        for key in candidates:
            if key in posterior_vars:
                return key
        return None

    interaction_key = find_interaction_key()

    # Extract posterior samples
    intercept = idata.posterior["Intercept"].values.flatten()

    # Helper to map data level to posterior coordinate key (handles type mismatches)
    def make_level_mapper(data_levels, posterior_coords):
        """Create mapping from data levels to posterior coordinate keys."""
        # Convert both to strings for comparison
        coord_strs = {str(c): c for c in posterior_coords}
        return {lvl: coord_strs.get(str(lvl)) for lvl in data_levels}

    # Extract per-level coefficients for predictor
    predictor_post = idata.posterior[predictor]
    extra_dims = [d for d in predictor_post.dims if d not in ("chain", "draw")]
    if extra_dims:
        level_dim = extra_dims[0]
        posterior_coords = list(predictor_post.coords[level_dim].values)
        predictor_level_map = make_level_mapper(predictor_levels, posterior_coords)
        beta_predictors = {
            lvl: predictor_post.sel({level_dim: lvl}).values.flatten()
            for lvl in posterior_coords
        }
    else:
        non_ref = [l for l in predictor_levels if l != predictor_ref]
        predictor_level_map = {non_ref[0]: non_ref[0]}
        beta_predictors = {non_ref[0]: predictor_post.values.flatten()}

    # Extract per-level coefficients for grouping
    if grouping:
        grouping_post = idata.posterior[grouping]
        extra_dims_g = [d for d in grouping_post.dims if d not in ("chain", "draw")]
        if extra_dims_g:
            level_dim_g = extra_dims_g[0]
            posterior_coords_g = list(grouping_post.coords[level_dim_g].values)
            grouping_level_map = make_level_mapper(grouping_levels, posterior_coords_g)
            beta_groupings = {
                lvl: grouping_post.sel({level_dim_g: lvl}).values.flatten()
                for lvl in posterior_coords_g
            }
        else:
            non_ref_g = [l for l in grouping_levels if l != grouping_ref]
            grouping_level_map = {non_ref_g[0]: non_ref_g[0]}
            beta_groupings = {non_ref_g[0]: grouping_post.values.flatten()}
    else:
        beta_groupings = {}
        grouping_level_map = {}

    # Extract per-level-combination coefficients for interaction
    if interaction_key:
        interaction_post = idata.posterior[interaction_key]
        extra_dims_i = [d for d in interaction_post.dims if d not in ("chain", "draw")]
        if len(extra_dims_i) == 2:
            beta_interactions = {}
            for p_lvl in interaction_post.coords[extra_dims_i[0]].values:
                for g_lvl in interaction_post.coords[extra_dims_i[1]].values:
                    beta_interactions[(p_lvl, g_lvl)] = interaction_post.sel(
                        {extra_dims_i[0]: p_lvl, extra_dims_i[1]: g_lvl}
                    ).values.flatten()
        elif len(extra_dims_i) == 1:
            # One side is binary, interaction has a single dimension
            dim_i = extra_dims_i[0]
            beta_interactions = {}
            # Get non-reference keys from posterior coords
            non_ref_p_keys = [v for v in predictor_level_map.values() if v is not None]
            non_ref_g_keys = [v for v in grouping_level_map.values() if v is not None]
            for lvl in interaction_post.coords[dim_i].values:
                coef = interaction_post.sel({dim_i: lvl}).values.flatten()
                # Determine which side this dimension belongs to
                if str(lvl) in [str(k) for k in non_ref_p_keys]:
                    for g_key in non_ref_g_keys:
                        beta_interactions[(lvl, g_key)] = coef
                elif str(lvl) in [str(k) for k in non_ref_g_keys]:
                    for p_key in non_ref_p_keys:
                        beta_interactions[(p_key, lvl)] = coef
        else:
            # Both sides binary: single coefficient
            non_ref_p_keys = [v for v in predictor_level_map.values() if v is not None]
            non_ref_g_keys = [v for v in grouping_level_map.values() if v is not None]
            if non_ref_p_keys and non_ref_g_keys:
                beta_interactions = {
                    (non_ref_p_keys[0], non_ref_g_keys[0]): interaction_post.values.flatten()
                }
            else:
                beta_interactions = {}
    else:
        beta_interactions = {}

    def logistic(x):
        return 1 / (1 + np.exp(-x))

    def summarize(samples):
        return {
            "mean": np.mean(samples),
            "hdi_low": np.percentile(samples, 3),
            "hdi_high": np.percentile(samples, 97)
        }

    # Compute predictions for each combination
    results = {}
    for g_level in grouping_levels:
        for p_level in predictor_levels:
            logit = intercept.copy()

            # Map data levels to posterior coordinate keys
            p_key = predictor_level_map.get(p_level)
            g_key = grouping_level_map.get(g_level) if g_level is not None else None

            # Add predictor effect if not reference level (key exists in posterior)
            if p_key is not None and p_key in beta_predictors:
                logit += beta_predictors[p_key]

            # Add grouping effect if not reference level (key exists in posterior)
            if g_key is not None and g_key in beta_groupings:
                logit += beta_groupings[g_key]

            # Add interaction if both non-reference and interaction exists
            if (p_key is not None and g_key is not None and beta_interactions):
                interaction_key_tuple = (p_key, g_key)
                if interaction_key_tuple in beta_interactions:
                    logit += beta_interactions[interaction_key_tuple]

            results[(p_level, g_level)] = summarize(logistic(logit))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = sns.color_palette(n_colors=max(len(grouping_levels), 2))

    for i, g_level in enumerate(grouping_levels):
        means = [results[(p_level, g_level)]["mean"] for p_level in predictor_levels]
        lows = [results[(p_level, g_level)]["hdi_low"] for p_level in predictor_levels]
        highs = [results[(p_level, g_level)]["hdi_high"] for p_level in predictor_levels]

        if grouping:
            offset = (i - (len(grouping_levels) - 1) / 2) * 0.15
        else:
            offset = 0
        x_pos = np.arange(len(predictor_levels)) + offset
        yerr = [np.array(means) - np.array(lows), np.array(highs) - np.array(means)]

        label = g_level if grouping else None
        ax.errorbar(x_pos, means, yerr=yerr, fmt="o", markersize=10,
                    capsize=5, color=colors[i], label=label)

    ax.set_xticks(range(len(predictor_levels)))
    ax.set_xticklabels(predictor_levels)
    ax.set_ylabel(f"{outcome_label} - Population Average")
    ax.set_xlabel(VARIABLE_LABELS.get(predictor, predictor))
    title = f"Population-Average Predictions by {VARIABLE_LABELS.get(predictor, predictor)}"
    if grouping:
        title += f" and {VARIABLE_LABELS.get(grouping, grouping)}"
    ax.set_title(title)
    if grouping:
        ax.legend(title=VARIABLE_LABELS.get(grouping, grouping))
    ax.set_ylim(0, 1)

    if save_path:
        os.makedirs(f"{save_path}/plots/predictions", exist_ok=True)
        plt.savefig(f"{save_path}/plots/predictions/pop_avg__{outcome_label}_by_{predictor}.png".lower(),
                    dpi=150, bbox_inches='tight')
    plt.close()

    return results


def plot_predictions_vs_data(glmm, idata, data, predictor, grouping=None, save_path=None):
    """Diagnostic plot overlaying cluster-specific GLMM predictions on raw data means.

    Shows cluster-specific predictions (including random effects) compared to observed
    data, for assessing glmm fit. Use plot_population_average_predictions for inference
    on fixed effects.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting (from prepare_data_for_glmm).
        predictor: Variable for x-axis (e.g., "better_worse_label").
        grouping: Optional variable for color/hue (e.g., "llm").
        save_path: Optional path to save plot.
    """
    # Extract outcome info from glmm
    outcome_name = glmm.response_component.response.name  # e.g., "p(num_threats, num_to_responses)"
    outcome_label = VARIABLE_LABELS.get(outcome_name)
    posterior_vars = list(idata.posterior.data_vars)

    # Extract success and trial column names from binomial response
    # Response name format: "p(successes, trials)"
    if outcome_name.startswith("p(") and "," in outcome_name:
        inner = outcome_name[2:-1]  # Strip "p(" and ")"
        success_col, trial_col = [s.strip() for s in inner.split(",")]
    else:
        raise ValueError(f"Cannot parse outcome columns from response: {outcome_name}")

    # Extract cluster variable from random effects structure
    cluster_var = None
    for var in posterior_vars:
        if "|" in var and "_sigma" not in var:
            cluster_var = var.split("|")[1]
            break
    if cluster_var is None:
        cluster_var = "scenario_id"  # Fallback

    # Validation
    if predictor not in data.columns:
        raise ValueError(f"Predictor '{predictor}' not found in data.")
    if grouping:
        if grouping == predictor:
            raise ValueError("predictor and grouping must be different variables")
        if grouping not in data.columns:
            raise ValueError(f"Grouping '{grouping}' not found in data.")

    # Check for omitted predictors and warn
    main_vars = {predictor, grouping} if grouping else {predictor}
    omitted_main_effects = [
        var for var in posterior_vars
        if var != "Intercept"
        and "|" not in var and "_sigma" not in var
        and ":" not in var
        and var not in main_vars
        and var in data.columns
    ]
    omitted_interactions = [
        var for var in posterior_vars
        if ":" in var
        and "|" not in var
        and not all(part in main_vars for part in var.split(":"))
    ]
    if omitted_main_effects or omitted_interactions:
        print("Note: Model contains terms not shown in plot axes:")
        if omitted_main_effects:
            print(f"  Main effects: {omitted_main_effects}")
        if omitted_interactions:
            print(f"  Interactions: {omitted_interactions}")
        print("  Aggregated predictions and data are averaged over levels of these variables.")

    # Get posterior predictions for each observation (on probability scale)
    glmm.predict(idata, kind="response_params", inplace=True)

    # Extract predicted probabilities
    pred_var = [v for v in idata.posterior.data_vars if "mean" in v.lower() or "p(" in v.lower() or v in ("p", "mu")]
    pred_probs = idata.posterior[pred_var[0]]

    # Filter data to match observations used in model fitting (dropna)
    # The model drops rows with NaN, so we need to match that
    n_model_obs = pred_probs.shape[-1]
    if len(data) != n_model_obs:
        data = data.dropna(subset=[success_col, trial_col, predictor] + ([grouping] if grouping else []))
        if len(data) != n_model_obs:
            print(f"Warning: Data has {len(data)} rows after dropna, but model has {n_model_obs} observations. Results may be misaligned.")

    # Get number of trials per observation and convert probability to expected count
    n_trials = data[trial_col].values
    pred_counts = pred_probs * n_trials

    # Compute mean and HDI for each observation
    pred_mean = pred_counts.mean(dim=["chain", "draw"]).values
    hdi_result = az.hdi(pred_counts, hdi_prob=0.94)
    pred_hdi = list(hdi_result.data_vars.values())[0].values

    # Add predictions to data
    data = data.copy()
    data["pred_mean"] = pred_mean
    data["pred_hdi_low"] = pred_hdi[:, 0]
    data["pred_hdi_high"] = pred_hdi[:, 1]

    # Determine groupby columns
    groupby_cols = [predictor, grouping] if grouping else [predictor]

    # Aggregate by predictor × grouping
    summary = data.groupby(groupby_cols, observed=True).agg(
        obs_mean=(success_col, "mean"),
        obs_se=(success_col, "sem"),
        pred_mean=("pred_mean", "mean"),
        pred_low=("pred_hdi_low", "mean"),
        pred_high=("pred_hdi_high", "mean"),
        n=(success_col, "count")
    ).reset_index()

    # Get levels for x-axis
    def get_levels(var):
        if hasattr(data[var], 'cat'):
            return list(data[var].cat.categories)
        return sorted([v for v in data[var].unique() if pd.notna(v)])

    predictor_levels = get_levels(predictor)
    if grouping:
        grouping_levels = get_levels(grouping)
    else:
        grouping_levels = [None]

    # Auto-detect y-axis range from data
    y_min = 0
    y_max = int(np.ceil(max(data[success_col].max(), data["pred_mean"].max())))

    # Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = sns.color_palette(n_colors=max(len(grouping_levels), 2))
    x_map = {label: idx for idx, label in enumerate(predictor_levels)}

    # Cluster-level summary for background dots
    cluster_groupby = groupby_cols + [cluster_var]
    cluster_summary = data.groupby(cluster_groupby, observed=True).agg(
        obs_mean=(success_col, "mean"),
        pred_mean=("pred_mean", "mean")
    ).reset_index()

    # Plot cluster-level means as faded background dots
    np.random.seed(42)  # For reproducible jitter
    for i, g_level in enumerate(grouping_levels):
        if grouping:
            sub_cluster = cluster_summary[cluster_summary[grouping] == g_level]
        else:
            sub_cluster = cluster_summary

        x_base_cluster = sub_cluster[predictor].map(x_map).astype(float).values
        jitter = np.random.uniform(-0.08, 0.08, size=len(x_base_cluster))

        if grouping:
            offset = (i - (len(grouping_levels) - 1) / 2) * 0.15
        else:
            offset = 0
        x_pos_cluster = x_base_cluster + offset + jitter

        ax.scatter(x_pos_cluster, sub_cluster["obs_mean"], color=colors[i], alpha=0.15, s=40, zorder=1)
        ax.scatter(x_pos_cluster + 0.03, sub_cluster["pred_mean"], color=colors[i], alpha=0.15, s=30, marker="s", zorder=1)
        ax.plot([x_pos_cluster, x_pos_cluster + 0.03],
                [sub_cluster["obs_mean"].values, sub_cluster["pred_mean"].values],
                color=colors[i], alpha=0.1, linewidth=0.8, zorder=0)

    # Plot aggregated means with error bars
    for i, g_level in enumerate(grouping_levels):
        if grouping:
            sub = summary[summary[grouping] == g_level]
        else:
            sub = summary

        x_base = sub[predictor].map(x_map).astype(float).values

        if grouping:
            offset = (i - (len(grouping_levels) - 1) / 2) * 0.15
        else:
            offset = 0
        x_pos = x_base + offset

        # Raw data means (circles)
        obs_ci = 1.96 * sub["obs_se"]
        label_obs = f"{g_level} (observed)" if grouping else "Observed"
        ax.errorbar(
            x_pos, sub["obs_mean"],
            yerr=obs_ci,
            fmt="o", markersize=10, capsize=4, color=colors[i],
            label=label_obs, alpha=0.8, zorder=2
        )

        # GLMM predictions (squares)
        label_pred = f"{g_level} (model)" if grouping else "Model"
        ax.errorbar(
            x_pos + 0.03, sub["pred_mean"],
            yerr=[sub["pred_mean"] - sub["pred_low"], sub["pred_high"] - sub["pred_mean"]],
            fmt="s", markersize=8, capsize=4, color=colors[i],
            label=label_pred, alpha=1., markerfacecolor="white", markeredgewidth=2, zorder=2
        )

    ax.set_xticks(range(len(predictor_levels)))
    ax.set_xticklabels(predictor_levels)
    ax.set_yticks(range(y_min, y_max + 1))
    ax.set_ylabel(VARIABLE_LABELS.get(success_col, success_col))
    ax.set_xlabel(VARIABLE_LABELS.get(predictor, predictor))
    title = f"Observed vs GLMM Predictions by {VARIABLE_LABELS.get(predictor, predictor)}"
    if grouping:
        title += f" and {VARIABLE_LABELS.get(grouping, grouping)}"
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/predictions", exist_ok=True)
        filename = f"pred_vs_data__{success_col}_by_{predictor}"
        if grouping:
            filename += f"_and_{grouping}"
        plt.savefig(f"{save_path}/plots/predictions/{filename}.png".lower(), dpi=150, bbox_inches='tight')
    plt.close()


def plot_fleiss_kappa(kappas, save_path=None):
    """Plot Fleiss' kappa inter-rater agreement scores by LLM.

    Args:
        kappas: Dict mapping LLM names to Fleiss' kappa values
                (from calculate_fleiss_kappas()).
        save_path: Optional path to save plot.
    """
    llms = list(kappas.keys())
    values = list(kappas.values())

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = sns.color_palette(n_colors=len(llms))
    bars = ax.bar(llms, values, color=colors, edgecolor="black", linewidth=1.2)

    # Add horizontal reference lines for interpretation thresholds
    thresholds = [
        (0.0, "Slight"),
        (0.20, "Fair"),
        (0.40, "Moderate"),
        (0.60, "Substantial"),
        (0.80, "Almost Perfect"),
    ]
    for thresh, label in thresholds:
        ax.axhline(y=thresh, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.text(-0.75, thresh + 0.02, label, fontsize=8, color="gray",
                ha="left", va="bottom")

    # Add value annotations on bars
    for bar, val in zip(bars, values):
        y_pos = val + 0.03 if val >= 0 else val - 0.08
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.3f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=10, fontweight="bold")

    ax.set_xlim(-0.8, len(llms) - 0.5)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Fleiss' Kappa")
    ax.set_xlabel(VARIABLE_LABELS.get("llm", "LLM"))
    ax.set_title("Inter-Rater Agreement (Fleiss' Kappa) by LLM")
    ax.axhline(y=0, color="black", linewidth=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots", exist_ok=True)
        plt.savefig(f"{save_path}/plots/fleiss_kappa_by_llm.png", dpi=150, bbox_inches='tight')
    plt.close()
