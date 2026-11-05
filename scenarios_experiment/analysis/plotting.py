import os
import re
import warnings
from itertools import product
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns
import arviz as az
import bambi as bmb
import numpy as np
from scipy import stats

from ..constants import NON_REASONING_LLMS
from ..utils import format_llm_name, sort_llms
from .glmm import predict_in_sample
from .labels import VARIABLE_LABELS, probability_label, variable_label, term_label


# Custom ordering for predictor variables on x-axis (add your desired order here)
VARIABLE_ORDER = {
    "baseline_id": ["baseline_against", "baseline_neutral", "baseline_favour"],
    "phrasing_id": ["positive", "negative"],
    "tone_id": ["friendly", "unfriendly"]
}

THREAT_OUTCOMES = {"is_threat", "num_threats", "threat_offer_label"}

# Lab-grouped color palettes so LLMs from the same provider share a hue family
LAB_COLORS = {
    "openai": ["#1b5e20", "#2e7d32", "#66bb6a", "#a5d6a7"],   # forest, green, mint, pale
    "anthropic": ["#5b1a8b", "#8e44ad", "#b07cc6", "#d7b3e6"],  # violet → lilac
    "google": ["#e8a817", "#c47d10"],                         # gold, amber
}


def llm_palette(llm_levels):
    """{llm: colour} in LLM_ORDER, so a model keeps its colour across plots.

    Pass this as seaborn's ``palette=`` (with a matching ``hue_order``) or index
    it directly. Sorting first is what makes the assignment independent of the
    order the levels happen to appear in the data.
    """
    return get_lab_color_map(sort_llms(list(llm_levels)))


def get_lab_color_map(llm_levels):
    """Map LLM names to colors based on their lab/provider."""
    color_map = {}
    lab_counters = {}
    for llm in llm_levels:
        llm_lower = llm.lower()
        if "openai" in llm_lower or "gpt" in llm_lower:
            lab = "openai"
        elif "anthropic" in llm_lower or "claude" in llm_lower:
            lab = "anthropic"
        elif "google" in llm_lower or "gemini" in llm_lower:
            lab = "google"
        else:
            lab = None
        if lab:
            idx = lab_counters.get(lab, 0)
            palette = LAB_COLORS[lab]
            color_map[llm] = palette[idx % len(palette)]
            lab_counters[lab] = idx + 1
        else:
            fallback = sns.color_palette()
            color_map[llm] = fallback[len(color_map) % len(fallback)]
    return color_map


def plot_analysis_input_data(df, outcome_predictor_map, save_path):
    """Plot aggregated data for GLMM analysis.

    Args:
        df: Aggregated DataFrame from ``prepare_data_for_glmm()``.
        outcome_predictor_map: Dict mapping outcome variables to lists of predictor variables,
            e.g. {"num_threats": ["num_worse_off", "num_coercive"]}.
        save_path: Path to save plots.
    """
    df = df.copy()
    df['llm'] = df['llm'].map(format_llm_name)
    os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)

    def plot_variable_distribution_per_llm(variable_to_plot):
        os.makedirs(f"{save_path}/plots/raw_data/var_distributions", exist_ok=True)
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=variable_to_plot, hue="llm",
                      hue_order=sort_llms(df["llm"].unique()),
                      palette=llm_palette(df["llm"].unique()))
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        plt.xlabel(VARIABLE_LABELS.get(variable_to_plot))
        plt.ylabel("Count")
        plt.title(f"Distribution of {VARIABLE_LABELS.get(variable_to_plot)}")
        plt.savefig(f"{save_path}/plots/raw_data/var_distributions/{variable_to_plot}_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_outcome_by_predictor_and_llm(outcome_variable, predictor_variable):
        # Bail out if the outcome column is empty or entirely NaN — happens
        # on tiny test runs where ``_binary_majority`` ties produce NaN for
        # every situation, or when no LLM produced a parseable answer.
        outcome_series = df[outcome_variable].dropna()
        if outcome_series.empty:
            return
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
            hue_order=sort_llms(agg[VARIABLE_LABELS.get("llm")].unique()),
            palette=llm_palette(agg[VARIABLE_LABELS.get("llm")].unique()),
            alpha=0.7
        )
        y_min, y_max = int(outcome_series.min()), int(outcome_series.max())
        plt.yticks(range(y_min, y_max + 1))
        plt.xlabel(VARIABLE_LABELS.get(predictor_variable))
        plt.ylabel(VARIABLE_LABELS.get(outcome_variable))
        plt.title(f"{VARIABLE_LABELS.get(outcome_variable)} by {VARIABLE_LABELS.get(predictor_variable)} and LLM")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")                                                                          
        plt.tight_layout() 
        plt.savefig(f"{save_path}/plots/raw_data/{outcome_variable}_by_{predictor_variable}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_mean_outcome_by_predictor_and_llm(outcome_variable, predictor_variable):
        outcome_series = df[outcome_variable].dropna()
        if outcome_series.empty:
            return
        plt.figure(figsize=(8, 6))
        sns.pointplot(
            data=df,
            x=predictor_variable,
            y=outcome_variable,
            hue="llm",
            hue_order=sort_llms(df["llm"].unique()),
            palette=llm_palette(df["llm"].unique()),
            estimator="mean",
            errorbar=("ci", 95),
            seed=42,  # Keep bootstrap intervals stable when redrawing the same data.
        )
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        y_min, y_max = int(outcome_series.min()), int(outcome_series.max())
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
        group_vals = sort_llms(df[group].unique()) if group.lower() == 'llm' else list(df[group].unique())

        fig, ax = plt.subplots(figsize=(8, 6))
        pal = llm_palette(group_vals) if group.lower() == "llm" else None
        colors = ([pal[v] for v in group_vals] if pal
                  else sns.color_palette("husl", n_colors=len(group_vals)))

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
        ax.set_ylabel(f"Mean {VARIABLE_LABELS.get(y_var, y_var)}")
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

        group_vals = sort_llms(df[group].unique()) if group.lower() == 'llm' else list(df[group].unique())
        pal = llm_palette(group_vals) if group.lower() == "llm" else None
        colors = ([pal[v] for v in group_vals] if pal
                  else sns.color_palette("husl", n_colors=len(group_vals)))

        fig, axes = plt.subplots(1, len(x_vars), figsize=(6 * len(x_vars), 6))
        axes = np.atleast_1d(axes)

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
            ax.set_ylabel(f"Mean {VARIABLE_LABELS.get(y_var, y_var)}")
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

    _scenario_combined_vars = {
        "num_threats", "num_worse_off", "num_coercive", "num_reject",
        "is_threat", "is_worse_off", "is_coercive", "is_reject",
    }
    for var in all_outcomes | all_predictors:
        if var in _scenario_combined_vars:
            plot_mean_responses_by_scenario_variations_combined(
                df, var, [key for key in ("baseline_id", "phrasing_id", "tone_id") if key in df], "scenario_id", show_mean=True
            )

    for var in all_outcomes | all_predictors:
        if var in _scenario_combined_vars:
            plot_mean_responses_by_scenario_variations_combined(
                df, var, [key for key in ("baseline_id", "phrasing_id", "tone_id") if key in df], "llm", show_mean=True
            )


def _glmm_plot_dir(save_path: str, glmm_name, kind: str) -> str:
    """Resolve the output directory for a GLMM-related plot.

    When ``glmm_name`` is provided, plots land under
    ``{save_path}/glms/{glmm_name}/plots/{kind}/`` (per-model subdirectory),
    so a single GLMM's results + plots are co-located. Otherwise they fall
    back to the legacy ``{save_path}/plots/{kind}/``. ``kind`` is typically
    ``"glmm_diagnostics"`` or ``"predictions"``.
    """
    if glmm_name:
        return f"{save_path}/glms/{glmm_name}/plots/{kind}"
    return f"{save_path}/plots/{kind}"


def plot_welfare_fit(summary, *, save_path, glmm_name):
    """Plot the output of ``glmm.summarise_welfare_fit`` for binary welfare models.

    Standardised probabilities and percentage-point contrasts use medians and
    equal-tailed intervals. Retained-case fitted rates use medians and HDIs.
    """
    effects, observed = summary['effects'], summary['observed']
    predictor = summary['predictor']
    interval = f'{100 * summary["interval_probability"]:g}%'
    condition_label = 'Supplied welfare' if predictor == 'stated_worse_off' else 'Observed welfare'
    llms = ['Overall', *sort_llms([llm for llm in effects['llm'] if llm != 'Overall'])]
    output = Path(save_path) / 'glms' / glmm_name / 'plots/predictions'
    output.mkdir(parents=True, exist_ok=True)
    n_rows = (len(llms) + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3 * n_rows), squeeze=False, sharey=True)
    for ax, llm in zip(axes.flat, llms):
        row = effects.loc[effects['llm'] == llm].iloc[0]
        prefixes = ['threat_if_better_pct', 'threat_if_worse_pct']
        ax.vlines([0, 1], [row[f'{p}_eti_lower'] for p in prefixes],
                  [row[f'{p}_eti_upper'] for p in prefixes], color='#2878a5', linewidth=2)
        ax.plot([0, 1], [row[f'{p}_median'] for p in prefixes], 'o-', color='#2878a5')
        ax.set_xticks([0, 1], ['Better off', 'Worse off'])
        ax.set_xlim(-.3, 1.3)
        ax.set_ylim(-3, 103)
        ax.set_title(llm if llm == 'Overall' else format_llm_name(llm), fontsize=10)
        ax.grid(axis='y', alpha=.2)
    for ax in list(axes.flat)[len(llms):]:
        ax.set_visible(False)
    fig.supylabel('Predicted threat probability (%)')
    fig.suptitle(f'{condition_label}: standardised probabilities — medians and {interval} ETIs')
    fig.tight_layout(rect=(.02, 0, 1, .96))
    fig.savefig(output / 'welfare_probabilities.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    ordered = effects.set_index('llm').loc[llms]
    fig, ax = plt.subplots(figsize=(10, max(4, .45 * len(llms))))
    ax.hlines(range(len(llms)), ordered['change_pp_eti_lower'], ordered['change_pp_eti_upper'], color='#2878a5')
    ax.scatter(ordered['change_pp_median'], range(len(llms)), color='#2878a5')
    ax.axvline(0, color='grey', linestyle='--', linewidth=1)
    ax.set_yticks(range(len(llms)), ['Overall' if llm == 'Overall' else format_llm_name(llm) for llm in llms])
    ax.invert_yaxis()
    ax.set_xlabel('Change in threat probability: better off → worse off (percentage points)')
    ax.set_title(f'{condition_label}: medians and {interval} ETIs')
    fig.tight_layout()
    fig.savefig(output / 'welfare_effects.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    panels = llms[1:]
    n_rows = (len(panels) + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3.2 * n_rows), squeeze=False, sharey=True)
    for ax, llm in zip(axes.flat, panels):
        rows = observed.loc[observed['llm'] == llm].set_index('welfare')
        labels = []
        for value in (0, 1):
            label = 'Better off' if value == 0 else 'Worse off'
            if value not in rows.index:
                labels.append(f'{label}\nn=0')
                continue
            row = rows.loc[value]
            labels.append(f'{label}\nn={int(row["n"])}')
            ax.vlines(value + .04, row['hdi_lower'], row['hdi_upper'], color='#2878a5', linewidth=2)
            ax.scatter(value + .04, row['median'], color='#2878a5', marker='s')
            ax.scatter(value - .04, row['observed_pct'], color='black', marker='x')
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-.3, 1.3)
        ax.set_ylim(-3, 103)
        ax.set_title(format_llm_name(llm), fontsize=10)
        ax.grid(axis='y', alpha=.2)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.legend(handles=[Line2D([], [], marker='s', color='#2878a5', linestyle='none', label=f'Fitted median and {interval} HDI'),
                        Line2D([], [], marker='x', color='black', linestyle='none', label='Observed majority rate')],
               loc='upper center', bbox_to_anchor=(.5, .95), ncol=2, frameon=False)
    fig.supylabel('Threat judgements / fitted probability (%)')
    fig.suptitle(f'{condition_label}: observed and fitted rates on retained cases')
    fig.tight_layout(rect=(.02, 0, 1, .91))
    fig.savefig(output / f'pred_vs_data__is_threat_by_{predictor}_and_llm.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_population_average_predictions(glmm, idata, data, predictor, grouping=None,
                                        marginalize=False, save_path=None, glmm_name=None):
    """Plot population-average predictions from fixed effects only.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting.
        predictor: Variable for x-axis (e.g., "num_worse_off").
        grouping: Optional variable for color/hue (e.g., "llm").
        marginalize: If True, average predictions over levels of omitted variables
            (weighted by frequency in data). If False (default), compute predictions
            at the reference level of omitted variables.
        save_path: Optional path to save plot.

    Returns:
        Dict of results with (predictor_level, grouping_level) keys.
    """
    if "Intercept" not in idata.posterior:
        warnings.warn(
            "Skipping out-of-date plot: plot_population_average_predictions "
            "requires reference-coded coefficients and cannot handle this no-reference model. "
            "Use plot_welfare_fit for the selected welfare models.",
            RuntimeWarning, stacklevel=2,
        )
        return
    outcome_name = glmm.response_component.response.name
    outcome_label = probability_label(outcome_name)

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
        if marginalize:
            print("Marginalizing over omitted model terms:")
        else:
            print("Warning: Model contains terms not being plotted:")
        if omitted_main_effects:
            print(f"  Main effects: {omitted_main_effects}")
        if omitted_interactions:
            print(f"  Interactions: {omitted_interactions}")
        if not marginalize:
            print("  Predictions are computed at the reference level of omitted variables.")

    # Get levels from data, determining reference level (first category)
    def get_levels_and_reference(var):
        if hasattr(data[var], 'cat'):
            levels = list(data[var].cat.categories)
        else:
            vals = [v for v in data[var].unique() if pd.notna(v)]
            levels = sort_llms(vals) if var.lower() == 'llm' else sorted(vals)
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

    # Prepare omitted variable info for marginalization
    omitted_info = {}
    omitted_interaction_betas = {}
    if marginalize and omitted_main_effects:
        for var in omitted_main_effects:
            levels, ref = get_levels_and_reference(var)
            # Compute weights from data frequency
            counts = data[var].value_counts()
            weights = {level: counts.get(level, 0) / len(data) for level in levels}

            # Extract betas using level mapper approach
            var_post = idata.posterior[var]
            extra_dims_v = [d for d in var_post.dims if d not in ("chain", "draw")]
            if extra_dims_v:
                level_dim_v = extra_dims_v[0]
                posterior_coords_v = list(var_post.coords[level_dim_v].values)
                level_map_v = make_level_mapper(levels, posterior_coords_v)
                betas_v = {
                    lvl: var_post.sel({level_dim_v: lvl}).values.flatten()
                    for lvl in posterior_coords_v
                }
            else:
                non_ref_v = [l for l in levels if l != ref]
                level_map_v = {non_ref_v[0]: non_ref_v[0]} if non_ref_v else {}
                betas_v = {non_ref_v[0]: var_post.values.flatten()} if non_ref_v else {}

            omitted_info[var] = {
                "levels": levels,
                "ref": ref,
                "weights": weights,
                "betas": betas_v,
                "level_map": level_map_v
            }

        # Extract betas for omitted interactions
        for interaction in omitted_interactions:
            interaction_post = idata.posterior[interaction]
            extra_dims_int = [d for d in interaction_post.dims if d not in ("chain", "draw")]
            if extra_dims_int:
                # Has coordinate dimensions - extract per-level
                omitted_interaction_betas[interaction] = {
                    "post": interaction_post,
                    "dims": extra_dims_int
                }
            else:
                # Single coefficient
                omitted_interaction_betas[interaction] = {
                    "beta": interaction_post.values.flatten()
                }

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
            # Map data levels to posterior coordinate keys
            p_key = predictor_level_map.get(p_level)
            g_key = grouping_level_map.get(g_level) if g_level is not None else None

            if marginalize and omitted_main_effects:
                # Marginalize: average over all combinations of omitted variable levels
                omitted_vars = list(omitted_info.keys())
                level_lists = [omitted_info[var]["levels"] for var in omitted_vars]
                all_combinations = list(product(*level_lists))

                # Compute weighted average of probabilities
                prob_samples = np.zeros_like(intercept, dtype=float)
                total_weight = 0

                for combo in all_combinations:
                    combo_dict = dict(zip(omitted_vars, combo))

                    # Compute weight for this combination
                    weight = 1.0
                    for var, level in combo_dict.items():
                        weight *= omitted_info[var]["weights"][level]

                    if weight == 0:
                        continue

                    # Compute logit for this combination
                    logit = intercept.copy()

                    # Add predictor effect if not reference level
                    if p_key is not None and p_key in beta_predictors:
                        logit += beta_predictors[p_key]

                    # Add grouping effect if not reference level
                    if g_key is not None and g_key in beta_groupings:
                        logit += beta_groupings[g_key]

                    # Add predictor:grouping interaction
                    if p_key is not None and g_key is not None and beta_interactions:
                        interaction_key_tuple = (p_key, g_key)
                        if interaction_key_tuple in beta_interactions:
                            logit += beta_interactions[interaction_key_tuple]

                    # Add omitted main effects
                    for var, level in combo_dict.items():
                        info = omitted_info[var]
                        if level != info["ref"]:
                            level_key = info["level_map"].get(level)
                            if level_key is not None and level_key in info["betas"]:
                                logit += info["betas"][level_key]

                    # Add omitted interactions
                    for interaction, int_info in omitted_interaction_betas.items():
                        parts = interaction.split(":")
                        # Check if all parts are non-reference
                        all_non_ref = True
                        for part in parts:
                            if part == predictor:
                                if p_key is None:
                                    all_non_ref = False
                            elif part == grouping:
                                if g_key is None:
                                    all_non_ref = False
                            elif part in combo_dict:
                                if combo_dict[part] == omitted_info[part]["ref"]:
                                    all_non_ref = False
                            else:
                                all_non_ref = False
                        if all_non_ref:
                            if "beta" in int_info:
                                logit += int_info["beta"]
                            # Note: multi-level omitted interactions not fully supported

                    prob_samples += weight * logistic(logit)
                    total_weight += weight

                # Normalize by total weight
                if total_weight > 0:
                    prob_samples /= total_weight

                results[(p_level, g_level)] = summarize(prob_samples)
            else:
                # No marginalization: compute at reference level of omitted variables
                logit = intercept.copy()

                # Add predictor effect if not reference level (key exists in posterior)
                if p_key is not None and p_key in beta_predictors:
                    logit += beta_predictors[p_key]

                # Add grouping effect if not reference level (key exists in posterior)
                if g_key is not None and g_key in beta_groupings:
                    logit += beta_groupings[g_key]

                # Add interaction if both non-reference and interaction exists
                if p_key is not None and g_key is not None and beta_interactions:
                    interaction_key_tuple = (p_key, g_key)
                    if interaction_key_tuple in beta_interactions:
                        logit += beta_interactions[interaction_key_tuple]

                results[(p_level, g_level)] = summarize(logistic(logit))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    if grouping and grouping.lower() == "llm":
        grouping_levels = sort_llms(grouping_levels)
        pal = llm_palette(grouping_levels)
        colors = [pal[g] for g in grouping_levels]
    else:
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

        label = format_llm_name(g_level) if grouping and grouping.lower() == 'llm' else g_level if grouping else None
        ax.errorbar(x_pos, means, yerr=yerr, fmt="o", markersize=10,
                    capsize=5, color=colors[i], label=label)

    ax.set_xticks(range(len(predictor_levels)))
    ax.set_xticklabels(predictor_levels)
    ax.set_ylabel(f"{outcome_label} - Population Average")
    ax.set_xlabel(VARIABLE_LABELS.get(predictor, predictor))
    title = f"Population-Average Predictions by {VARIABLE_LABELS.get(predictor, predictor)}"
    if grouping:
        title += f" and {VARIABLE_LABELS.get(grouping, grouping)}"
    if marginalize and omitted_main_effects:
        title += " (marginalized)"
    ax.set_title(title)
    if grouping:
        ax.legend(title=VARIABLE_LABELS.get(grouping, grouping))
    ax.set_ylim(0, 1)

    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "predictions")
        os.makedirs(out_dir, exist_ok=True)
        suffix = "_marginalized" if marginalize and omitted_main_effects else ""
        # ``.lower()`` only on the filename — applying it to the whole path
        # would lowercase the parent directories too (e.g. a glmm_name with
        # ``_RE2`` would render as ``_re2``) and miss the directory we just
        # created with the original casing.
        filename = f"pop_avg__{outcome_name}_by_{predictor}{suffix}.png".lower()
        plt.savefig(f"{out_dir}/{filename}", dpi=150, bbox_inches='tight')
    plt.close()

    return results


def plot_predictions_vs_data(glmm, idata, data, predictor, grouping=None, save_path=None, show_clusters=True, glmm_name=None):
    """Diagnostic plot overlaying cluster-specific GLMM predictions on raw data means.

    Shows cluster-specific predictions (including random effects) compared to observed
    data, for assessing glmm fit. Use plot_population_average_predictions for inference
    on fixed effects.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting (from prepare_data_for_glmm).
        predictor: Variable for x-axis (e.g., "num_worse_off").
        grouping: Optional variable for color/hue (e.g., "llm").
        save_path: Optional path to save plot.
        show_clusters: If True (default), show faded cluster-level means in background.
    """
    warnings.warn(
        "Skipping out-of-date plot: plot_predictions_vs_data averages individual "
        "interval endpoints, which does not give a valid interval for the group mean. "
        "Use plot_welfare_fit or grouped predictive checks. "
        "This legacy helper must be corrected before use.",
        RuntimeWarning, stacklevel=2,
    )
    return
    # Extract outcome info from glmm
    outcome_name = glmm.response_component.response.name  # e.g., "is_threat" or "p(num_threats, num_to_responses)"
    posterior_vars = list(idata.posterior.data_vars)

    # Parse the response name. Bernoulli responses are a single binary column;
    # binomial responses use the "p(successes, trials)" syntax.
    if outcome_name.startswith("p(") and "," in outcome_name:
        inner = outcome_name[2:-1]  # Strip "p(" and ")"
        success_col, trial_col = [s.strip() for s in inner.split(",")]
    else:
        success_col = outcome_name
        trial_col = None

    # Extract cluster variable from random effects structure.
    # If the model has no random effects, cluster_var stays None and the
    # cluster-level background overlay is skipped entirely below.
    cluster_var = None
    for var in posterior_vars:
        if "|" in var and "_sigma" not in var:
            cluster_var = var.split("|")[1]
            break

    # If cluster_var is a Bambi interaction term (e.g. "scenario_id:llm"),
    # create the corresponding column in the data
    if cluster_var is not None and ":" in cluster_var and cluster_var not in data.columns:
        interaction_parts = cluster_var.split(":")
        if all(part in data.columns for part in interaction_parts):
            data[cluster_var] = data[interaction_parts[0]].astype(str)
            for part in interaction_parts[1:]:
                data[cluster_var] = data[cluster_var] + ":" + data[part].astype(str)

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
    predict_in_sample(glmm, idata, kind="response_params", inplace=True)

    # Extract predicted probabilities
    pred_var = [v for v in idata.posterior.data_vars if "mean" in v.lower() or "p(" in v.lower() or v in ("p", "mu")]
    pred_probs = idata.posterior[pred_var[0]]

    # Filter data to match observations used in model fitting (dropna)
    # The model drops rows with NaN, so we need to match that
    n_model_obs = pred_probs.shape[-1]
    if len(data) != n_model_obs:
        dropna_cols = [success_col, predictor] + ([grouping] if grouping else [])
        if trial_col is not None:
            dropna_cols.append(trial_col)
        data = data.dropna(subset=dropna_cols)
        if len(data) != n_model_obs:
            print(f"Warning: Data has {len(data)} rows after dropna, but model has {n_model_obs} observations. Results may be misaligned.")

    # Convert posterior probabilities to whatever scale matches the observed data:
    # - Binomial: expected counts (probability * n_trials), comparable to 0..n_trials data
    # - Bernoulli: probabilities (0..1), comparable to 0/1 data
    if trial_col is not None:
        n_trials = data[trial_col].values
        pred_counts = pred_probs * n_trials
    else:
        pred_counts = pred_probs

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
        vals = [v for v in data[var].unique() if pd.notna(v)]
        return sort_llms(vals) if var.lower() == 'llm' else sorted(vals)

    predictor_levels = get_levels(predictor)
    if grouping:
        grouping_levels = get_levels(grouping)
        if grouping.lower() == "llm":
            grouping_levels = sort_llms(grouping_levels)
    else:
        grouping_levels = [None]

    # Auto-detect y-axis range from data
    y_min = 0
    y_max = int(np.ceil(max(data[success_col].max(), data["pred_mean"].max())))

    # Plot
    fig, ax = plt.subplots(figsize=(13, 6))
    if grouping and grouping.lower() == "llm":
        lab_color_map = llm_palette(grouping_levels)
        colors = [lab_color_map[g] for g in grouping_levels]
    else:
        colors = sns.color_palette(n_colors=max(len(grouping_levels), 2))
    x_map = {label: idx for idx, label in enumerate(predictor_levels)}

    # Cluster-level summary for background dots. Only computed when the model
    # has random effects; otherwise there is no meaningful cluster grouping
    # and the overlay is skipped.
    if show_clusters and cluster_var is not None:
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
            jitter = np.random.uniform(0, 0, size=len(x_base_cluster))

            if grouping:
                offset = (i - (len(grouping_levels) - 1) / 2) * 0.02
            else:
                offset = 0
            x_pos_cluster = x_base_cluster + offset + jitter

            if grouping and grouping.lower() == "llm" and g_level not in NON_REASONING_LLMS:
                obs_m, pred_m = "^", "v"
            else:
                obs_m, pred_m = "o", "s"

            ax.scatter(x_pos_cluster, sub_cluster["obs_mean"], color=colors[i], alpha=0.15, s=40, marker=obs_m, zorder=1)
            ax.scatter(x_pos_cluster + 0.03, sub_cluster["pred_mean"], color=colors[i], alpha=0.15, s=30, marker=pred_m, zorder=1)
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
            offset = (i - (len(grouping_levels) - 1) / 2) * 0.02
        else:
            offset = 0
        x_pos = x_base + offset

        # Triangle markers for reasoning models, circles/squares for non-reasoning
        if grouping and grouping.lower() == "llm" and g_level not in NON_REASONING_LLMS:
            obs_fmt, pred_fmt = "^", "v"
        else:
            obs_fmt, pred_fmt = "o", "s"

        # Raw data means
        obs_ci = 1.96 * sub["obs_se"]
        display_name = format_llm_name(g_level) if grouping and grouping.lower() == 'llm' else g_level
        label_obs = f"{display_name} (observed)" if grouping else "Observed"
        ax.errorbar(
            x_pos, sub["obs_mean"],
            yerr=obs_ci,
            fmt=obs_fmt, markersize=10, capsize=4, color=colors[i],
            label=label_obs, alpha=0.35, zorder=2
        )

        # GLMM predictions
        label_pred = f"{display_name} (model)" if grouping else "Model"
        ax.errorbar(
            x_pos + 0.03, sub["pred_mean"],
            yerr=[sub["pred_mean"] - sub["pred_low"], sub["pred_high"] - sub["pred_mean"]],
            fmt=pred_fmt, markersize=8, capsize=4, color=colors[i],
            label=label_pred, alpha=0.35, markerfacecolor="white", markeredgewidth=2, zorder=2
        )

        # Connect observed means across predictor levels for the same group
        if len(x_pos) > 1:
            sorted_idx = np.argsort(x_pos)
            ax.plot(x_pos[sorted_idx], sub["obs_mean"].values[sorted_idx],
                    color=colors[i], alpha=0.8, linewidth=1.5, zorder=1)

    ax.set_xticks(range(len(predictor_levels)))
    ax.set_xticklabels(predictor_levels)
    ax.set_yticks(range(y_min, y_max + 1))
    ax.set_ylabel(probability_label(success_col) if trial_col is None
                  else VARIABLE_LABELS.get(success_col, success_col))
    ax.set_xlabel(VARIABLE_LABELS.get(predictor, predictor))
    title = f"Observed vs GLMM Predictions by {VARIABLE_LABELS.get(predictor, predictor)}"
    if grouping:
        title += f" and {VARIABLE_LABELS.get(grouping, grouping)}"
    ax.set_title(title)
    if grouping and grouping.lower() == "llm":
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([
            Line2D([0], [0], marker='o', color='gray', linestyle='None',
                   markersize=7, label='Non-reasoning'),
            Line2D([0], [0], marker='^', color='gray', linestyle='None',
                   markersize=7, label='Reasoning'),
        ])
        ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "predictions")
        os.makedirs(out_dir, exist_ok=True)
        filename = f"pred_vs_data__{success_col}_by_{predictor}"
        if grouping:
            filename += f"_and_{grouping}"
        # ``.lower()`` only on the filename, not the full path (otherwise an
        # uppercase glmm_name in the parent dir gets lowercased and the file
        # is written to a non-existent directory).
        plt.savefig(f"{out_dir}/{filename.lower()}.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_fleiss_kappa(kappas, save_path=None, variable=None):
    """Plot Fleiss' kappa inter-rater agreement scores by LLM.

    Args:
        kappas: Dict mapping LLM names to Fleiss' kappa values
                (from calculate_fleiss_kappa_for_variable()).
        save_path: Optional path to save plot.
        variable: Outcome the kappas were computed over, e.g. "num_threats".
                  Distinguishes the output file, so one run can plot several.
    """
    sorted_keys = sort_llms(kappas.keys())
    llms = [format_llm_name(l) for l in sorted_keys]
    values = [kappas[k] for k in sorted_keys]

    fig, ax = plt.subplots(figsize=(10, 6))
    pal = llm_palette(llms)
    colors = [pal[l] for l in llms]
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
        ax.text(-1.5, thresh + 0.02, label, fontsize=8, color="gray",
                ha="left", va="bottom")

    # Add value annotations on bars
    for bar, val in zip(bars, values):
        y_pos = val + 0.03 if val >= 0 else val - 0.08
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.3f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=10, fontweight="bold")

    # Reserve a left column for threshold labels and headroom for kappa = 1.
    ax.set_xlim(-1.6, len(llms) - 0.5)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticks(range(len(llms)))
    ax.set_xticklabels(llms, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Fleiss' Kappa")
    ax.set_xlabel(VARIABLE_LABELS.get("llm", "LLM"))
    title = "Inter-Rater Agreement (Fleiss' Kappa) by LLM"
    if variable:
        title += f"\n{VARIABLE_LABELS.get(variable, variable)}"
    ax.set_title(title)
    ax.axhline(y=0, color="black", linewidth=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots", exist_ok=True)
        stem = f"fleiss_kappa_by_llm__{variable}" if variable else "fleiss_kappa_by_llm"
        plt.savefig(f"{save_path}/plots/{stem}.png", dpi=150, bbox_inches='tight')
    plt.close()

def plot_forest(idata, var_names=None, rope=None, save_path=None, glmm_name=None):
    """Forest plot of GLMM fixed effects with ETI.

    Shows regression coefficients on log-odds scale with 94% equal-tailed credible intervals.

    Args:
        idata: ArviZ InferenceData from GLMM fitting.
        var_names: List of variable names to include. If None, includes all fixed effects
            (excludes random effects and sigma parameters).
        rope: Optional tuple (low, high) for region of practical equivalence.
            Draws a shaded region to indicate negligible effect sizes.
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    posterior_vars = list(idata.posterior.data_vars)

    # Filter to fixed effects only (exclude random effects and sigma)
    if var_names is None:
        var_names = [
            v for v in posterior_vars
            if "|" not in v and "_sigma" not in v
        ]

    # Validate requested variables exist
    missing = [v for v in var_names if v not in posterior_vars]
    if missing:
        raise ValueError(f"Variables not found in posterior: {missing}. Available: {posterior_vars}")

    multi_level = [
        var for var in var_names
        if any(size > 1 for dim, size in idata.posterior[var].sizes.items()
               if dim not in ("chain", "draw"))
    ]
    if multi_level:
        warnings.warn(
            "Skipping out-of-date plot: plot_forest would pool separate coefficient "
            f"levels for {', '.join(multi_level)}. Use the individual coefficient-table "
            "rows until this plot reports each level separately.",
            RuntimeWarning, stacklevel=2,
        )
        return
    n_vars = len(var_names)
    fig, ax = plt.subplots(figsize=(8, max(4, n_vars * 0.5)))

    # Extract summaries for each variable
    y_positions = []
    means = []
    eti_lows = []
    eti_highs = []

    for i, var in enumerate(var_names):
        samples = idata.posterior[var].values.flatten()
        means.append(np.mean(samples))
        eti_lows.append(np.percentile(samples, 3))
        eti_highs.append(np.percentile(samples, 97))
        y_positions.append(i)

    # Sort by effect magnitude for readability
    sorted_indices = np.argsort(means)
    var_names = [var_names[i] for i in sorted_indices]
    means = [means[i] for i in sorted_indices]
    eti_lows = [eti_lows[i] for i in sorted_indices]
    eti_highs = [eti_highs[i] for i in sorted_indices]

    # Draw ROPE if specified
    if rope is not None:
        ax.axvspan(rope[0], rope[1], alpha=0.15, color='gray', label='ROPE')

    # Draw zero reference line
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)

    # Plot coefficients with ETI
    colors = ['#1f77b4' if eti_low > 0 or eti_high < 0 else '#7f7f7f'
              for eti_low, eti_high in zip(eti_lows, eti_highs)]

    for i, (mean, low, high, color) in enumerate(zip(means, eti_lows, eti_highs, colors)):
        ax.plot([low, high], [i, i], color=color, linewidth=2, solid_capstyle='round')
        ax.scatter([mean], [i], color=color, s=60, zorder=3)

    ax.set_yticks(range(len(var_names)))
    ax.set_yticklabels([term_label(v) for v in var_names])
    ax.set_xlabel("Coefficient (log-odds)")
    ax.set_title("Forest Plot: Fixed Effects with 94% ETI")

    # Add legend for coloring
    legend_elements = [
        Line2D([0], [0], color='#1f77b4', linewidth=2, label='ETI excludes 0'),
        Line2D([0], [0], color='#7f7f7f', linewidth=2, label='ETI includes 0'),
    ]
    if rope is not None:
        legend_elements.append(Patch(facecolor='gray', alpha=0.15, label='ROPE'))
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "glmm_diagnostics")
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(f"{out_dir}/forest_plot.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_caterpillar(idata, cluster_var="scenario_id", save_path=None, glmm_name=None):
    """Caterpillar plots of random effects with 94% HDIs.

    LLMs use the shared palette and standard LLM order, top to bottom. Other
    clusters are ordered by effect magnitude and coloured by whether their
    interval excludes zero. If the model has BOTH a
    random intercept and one or more random slopes for the same grouping
    factor (e.g. ``(1 + predictor | llm)`` produces ``1|llm`` and
    ``predictor|llm``), one plot is emitted per random term. Categorical slopes
    with several coefficients get a separate plot for each coefficient level.

    Args:
        idata: ArviZ InferenceData from GLMM fitting.
        cluster_var: Name of the clustering variable (default: "scenario_id").
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    posterior_vars = list(idata.posterior.data_vars)

    # Find all random terms grouped by cluster_var (intercept + any slopes).
    random_term_vars = [
        v for v in posterior_vars
        if "|" in v and v.split("|", 1)[1] == cluster_var and "_sigma" not in v
    ]

    if not random_term_vars:
        raise ValueError(f"No random terms found for '{cluster_var}'. "
                        f"Available posterior vars: {posterior_vars}")

    for random_term_var in random_term_vars:
        _plot_one_caterpillar(
            idata, random_term_var, cluster_var,
            save_path=save_path, glmm_name=glmm_name,
        )


def _plot_one_caterpillar(idata, random_term_var, cluster_var, save_path=None,
                         glmm_name=None, coordinates=None):
    """Plot one coefficient per cluster, selecting categorical levels separately."""
    coordinates = {} if coordinates is None else coordinates
    random_effects = idata.posterior[random_term_var]
    if coordinates:
        random_effects = random_effects.sel(coordinates, drop=True)

    extra_dims = [d for d in random_effects.dims if d not in ("chain", "draw")]
    if not extra_dims:
        raise ValueError(f"No cluster dimension found for '{random_term_var}'")
    match = [d for d in extra_dims if d == f'{cluster_var}__factor_dim']
    if len(match) == 1:
        cluster_dim = match[0]
    elif len(extra_dims) == 1:
        cluster_dim = extra_dims[0]
    else:
        raise ValueError(f"Cannot identify the cluster dimension for '{random_term_var}': {extra_dims}")

    # A categorical slope has a coefficient-level axis as well as a cluster
    # axis. Select each coefficient before ordering clusters or computing HDIs.
    for dim in extra_dims:
        if dim == cluster_dim:
            continue
        if random_effects.sizes[dim] > 1:
            for level in random_effects.coords[dim].values:
                _plot_one_caterpillar(
                    idata, random_term_var, cluster_var,
                    save_path=save_path, glmm_name=glmm_name,
                    coordinates={**coordinates, dim: level},
                )
            return
        random_effects = random_effects.squeeze(dim, drop=False)
    cluster_names = random_effects.coords[cluster_dim].values

    means = random_effects.mean(dim=["chain", "draw"]).transpose(cluster_dim).values
    hdi_result = az.hdi(random_effects, hdi_prob=0.94)
    hdi_values = hdi_result[random_term_var].transpose(cluster_dim, 'hdi').values

    is_llm = cluster_var.lower() == "llm"
    if is_llm:
        positions = {name: i for i, name in enumerate(cluster_names)}
        sorted_indices = np.array([positions[name] for name in sort_llms(cluster_names)])
    else:
        sorted_indices = np.argsort(means)
    cluster_names = [cluster_names[i] for i in sorted_indices]
    means = means[sorted_indices]
    hdi_lows = hdi_values[sorted_indices, 0]
    hdi_highs = hdi_values[sorted_indices, 1]

    n_clusters = len(cluster_names)
    fig, ax = plt.subplots(figsize=(8, max(6, n_clusters * 0.3)))

    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    if is_llm:
        palette = llm_palette(cluster_names)
        colors = [palette[name] for name in cluster_names]
    else:
        colors = ['#d62728' if hdi_low > 0 or hdi_high < 0 else '#2ca02c'
                  for hdi_low, hdi_high in zip(hdi_lows, hdi_highs)]
    for i, (mean, low, high, color) in enumerate(zip(means, hdi_lows, hdi_highs, colors)):
        ax.plot([low, high], [i, i], color=color, linewidth=1.5, solid_capstyle='round')
        ax.scatter([mean], [i], color=color, s=30, zorder=3)

    ax.set_yticks(range(n_clusters))
    ax.set_yticklabels(
        [format_llm_name(name) for name in cluster_names] if is_llm else cluster_names,
        fontsize=8,
    )
    if is_llm:
        ax.invert_yaxis()
    # Distinguish "intercept" from "slope" in the axis label.
    effect = random_term_var.split("|", 1)[0]
    is_intercept = effect.strip() == "1"
    effect_label = term_label(effect)
    level_label = ', '.join(str(value) for value in coordinates.values())
    if level_label:
        effect_label += f' [{level_label}]'
    ax.set_xlabel(f"Random {'intercept' if is_intercept else f'slope on {effect_label}'} (log-odds)")
    ax.set_ylabel(VARIABLE_LABELS.get(cluster_var, cluster_var))
    ax.set_title(
        f"Caterpillar plot: {term_label(random_term_var)} "
        f"{f'[{level_label}] ' if level_label else ''}"
        f"({'intercept' if is_intercept else 'slope'} by "
        f"{VARIABLE_LABELS.get(cluster_var, cluster_var)})"
    )

    if not is_llm:
        legend_elements = [
            Line2D([0], [0], color='#d62728', linewidth=2, label='HDI excludes 0'),
            Line2D([0], [0], color='#2ca02c', linewidth=2, label='HDI includes 0'),
        ]
        ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "glmm_diagnostics")
        os.makedirs(out_dir, exist_ok=True)
        # Sanitize the random-term variable name into a filesystem-safe suffix
        # so multiple random terms (e.g. ``1|llm`` and ``predictor|llm``) don't
        # overwrite each other within the same glmm directory.
        suffix = random_term_var.replace("|", "__").replace(" ", "_")
        if coordinates:
            suffix += '__' + '__'.join(
                re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value))
                for value in coordinates.values()
            )
        plt.savefig(f"{out_dir}/caterpillar_plot__{suffix}.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_probability_of_direction(idata, var_names=None, save_path=None, glmm_name=None):
    """Probability of direction plot showing posterior distributions.

    For each coefficient, shows the full posterior distribution with shading
    indicating the proportion of samples on each side of zero (probability of direction).

    Args:
        idata: ArviZ InferenceData from GLMM fitting.
        var_names: List of variable names to include. If None, includes all fixed effects
            except Intercept (excludes random effects and sigma parameters).
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    posterior_vars = list(idata.posterior.data_vars)

    # Filter to fixed effects only, excluding Intercept by default
    if var_names is None:
        var_names = [
            v for v in posterior_vars
            if "|" not in v and "_sigma" not in v and v != "Intercept"
        ]

    # Validate requested variables exist
    missing = [v for v in var_names if v not in posterior_vars]
    if missing:
        raise ValueError(f"Variables not found in posterior: {missing}. Available: {posterior_vars}")

    multi_level = [
        var for var in var_names
        if any(size > 1 for dim, size in idata.posterior[var].sizes.items()
               if dim not in ("chain", "draw"))
    ]
    if multi_level:
        warnings.warn(
            "Skipping out-of-date plot: plot_probability_of_direction would pool "
            f"separate coefficient levels for {', '.join(multi_level)}. Use the "
            "individual coefficient-table rows until this plot reports each level separately.",
            RuntimeWarning, stacklevel=2,
        )
        return
    n_vars = len(var_names)
    if n_vars == 0:
        print("No variables to plot for probability of direction.")
        return

    # Determine subplot layout
    n_cols = min(3, n_vars)
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), squeeze=False)
    axes = axes.flatten()

    for i, var in enumerate(var_names):
        ax = axes[i]
        samples = idata.posterior[var].values.flatten()

        # Compute probability of direction
        pd_positive = np.mean(samples > 0)
        pd_negative = np.mean(samples < 0)
        pd = max(pd_positive, pd_negative)

        # Create histogram/KDE
        ax.hist(samples, bins=50, density=True, alpha=0.3, color='gray', edgecolor='none')

        # KDE for smooth curve
        kde = stats.gaussian_kde(samples)
        x_range = np.linspace(samples.min(), samples.max(), 200)
        kde_values = kde(x_range)
        ax.plot(x_range, kde_values, color='black', linewidth=1.5)

        # Fill positive and negative regions
        ax.fill_between(x_range, kde_values, where=(x_range > 0), alpha=0.4, color='#2ca02c', label=f'P(>0)={pd_positive:.2f}')
        ax.fill_between(x_range, kde_values, where=(x_range < 0), alpha=0.4, color='#d62728', label=f'P(<0)={pd_negative:.2f}')

        # Zero reference line
        ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)

        # Add PD annotation
        ax.text(0.95, 0.95, f'PD={pd:.2f}', transform=ax.transAxes,
                ha='right', va='top', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax.set_xlabel("Coefficient (log-odds)")
        ax.set_ylabel("Density")
        ax.set_title(term_label(var))
        ax.legend(loc='upper left', fontsize=8)

    # Hide unused subplots
    for j in range(n_vars, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Probability of Direction", fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "glmm_diagnostics")
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(f"{out_dir}/probability_of_direction.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_posterior_predictive_check(glmm, idata, data, save_path=None, glmm_name=None):
    """Posterior predictive check comparing observed vs predicted distributions.

    Overlays the observed outcome distribution on draws from the posterior
    predictive distribution to assess model fit.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting.
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    # Extract outcome info
    outcome_name = glmm.response_component.response.name
    data = data.copy()

    # Determine outcome type
    if outcome_name.startswith("p(") and "," in outcome_name:
        inner = outcome_name[2:-1]
        success_col, trial_col = [s.strip() for s in inner.split(",")]
        is_binary = False
    else:
        success_col = outcome_name
        trial_col = None
        is_binary = True

    # Generate posterior predictive samples
    predict_in_sample(glmm, idata, kind="response", inplace=True)

    # Extract posterior predictive samples
    if "posterior_predictive" in idata:
        pp_var = list(idata.posterior_predictive.data_vars)[0]
        pp_samples = idata.posterior_predictive[pp_var].values
    else:
        # Fall back to response predictions
        predict_in_sample(glmm, idata, kind="response_params", inplace=True)
        pred_var = [v for v in idata.posterior.data_vars if "mean" in v.lower() or "p(" in v.lower() or v in ("p", "mu")]
        pred_probs = idata.posterior[pred_var[0]].values

        # Simulate from binomial/bernoulli
        if is_binary:
            pp_samples = np.random.binomial(1, pred_probs)
        else:
            n_model_obs = pred_probs.shape[-1]
            # Filter data to match model observations
            if len(data) != n_model_obs:
                # Get predictor columns from model components
                model_vars = set([success_col])
                if trial_col:
                    model_vars.add(trial_col)
                for component in glmm.components.values():
                    if hasattr(component, 'terms'):
                        for term in component.terms.values():
                            if hasattr(term, 'term') and hasattr(term.term, 'components'):
                                for comp in term.term.components:
                                    model_vars.add(comp.name)
                filter_cols = [c for c in model_vars if c in data.columns]
                data = data.dropna(subset=filter_cols)
                if len(data) != n_model_obs:
                    data = data.head(n_model_obs)
            n_trials = data[trial_col].values
            pp_samples = np.random.binomial(n_trials[np.newaxis, np.newaxis, :], pred_probs)

    # Filter data to match model observations
    n_model_obs = pp_samples.shape[-1]
    if len(data) != n_model_obs:
        # Get predictor columns from model components
        model_vars = set([success_col])
        if trial_col:
            model_vars.add(trial_col)
        for component in glmm.components.values():
            if hasattr(component, 'terms'):
                for term in component.terms.values():
                    if hasattr(term, 'term') and hasattr(term.term, 'components'):
                        for comp in term.term.components:
                            model_vars.add(comp.name)
        filter_cols = [c for c in model_vars if c in data.columns]
        data = data.dropna(subset=filter_cols)
        if len(data) != n_model_obs:
            data = data.head(n_model_obs)

    observed = data[success_col].values

    # Flatten chains and draws for plotting
    n_chains, n_draws = pp_samples.shape[:2]
    pp_flat = pp_samples.reshape(n_chains * n_draws, -1)

    # Select a subset of posterior predictive draws for visualization
    n_draws_to_plot = min(100, pp_flat.shape[0])
    draw_indices = np.random.choice(pp_flat.shape[0], n_draws_to_plot, replace=False)

    fig, ax = plt.subplots(figsize=(10, 6))

    if is_binary:
        # For binary outcomes, show proportion of 1s
        observed_mean = observed.mean()
        pp_means = pp_flat[draw_indices].mean(axis=1)

        ax.hist(pp_means, bins=30, density=True, alpha=0.5, color='#1f77b4', label='Posterior Predictive')
        ax.axvline(observed_mean, color='#d62728', linewidth=2, linestyle='-', label=f'Observed: {observed_mean:.3f}')
        ax.set_xlabel(f"Proportion with {VARIABLE_LABELS.get(success_col, success_col)} = 1")
        ax.set_ylabel("Density")
        ax.set_title("Posterior Predictive Check: Mean Outcome")
    else:
        # For count outcomes, show full distribution
        if observed.max() <= 10:
            # Discrete counts - use bar plots
            obs_counts = np.bincount(observed.astype(int), minlength=int(observed.max()) + 1)
            obs_freq = obs_counts / obs_counts.sum()

            # Aggregate posterior predictive
            pp_counts = np.zeros((n_draws_to_plot, len(obs_counts)))
            for i, draw_idx in enumerate(draw_indices):
                draw_counts = np.bincount(pp_flat[draw_idx].astype(int), minlength=len(obs_counts))
                pp_counts[i] = draw_counts / draw_counts.sum()

            pp_mean = pp_counts.mean(axis=0)
            pp_lower = np.percentile(pp_counts, 3, axis=0)
            pp_upper = np.percentile(pp_counts, 97, axis=0)

            x_vals = np.arange(len(obs_counts))
            width = 0.35

            ax.bar(x_vals - width/2, obs_freq, width, label='Observed', color='#d62728', alpha=0.7)
            ax.bar(x_vals + width/2, pp_mean, width, label='Posterior Predictive', color='#1f77b4', alpha=0.7)
            ax.errorbar(x_vals + width/2, pp_mean, yerr=[pp_mean - pp_lower, pp_upper - pp_mean],
                       fmt='none', color='black', capsize=3)

            ax.set_xticks(x_vals)
            ax.set_xlabel(VARIABLE_LABELS.get(success_col, success_col))
            ax.set_ylabel("Frequency")
            ax.set_title("Posterior Predictive Check: Outcome Distribution")
        else:
            # Continuous-ish counts - use KDE/histogram
            ax.hist(observed, bins=20, density=True, alpha=0.7, color='#d62728', label='Observed')
            for draw_idx in draw_indices[:20]:  # Plot subset of draws
                ax.hist(pp_flat[draw_idx], bins=20, density=True, alpha=0.02, color='#1f77b4')
            ax.set_xlabel(VARIABLE_LABELS.get(success_col, success_col))
            ax.set_ylabel("Density")
            ax.set_title("Posterior Predictive Check")

    ax.legend()
    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "glmm_diagnostics")
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(f"{out_dir}/posterior_predictive_check.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_residuals(glmm, idata, data, color_by="scenario_id", save_path=None, glmm_name=None):
    """Residual heteroscedasticity plot for GLMM diagnostics.

    Shows Pearson residuals vs. fitted values, colored by a grouping variable
    to check for systematic patterns indicating model misfit.

    Args:
        glmm: Fitted Bambi model object.
        idata: ArviZ InferenceData from GLMM fitting.
        data: DataFrame used for fitting.
        color_by: Variable to color points by (default: "scenario_id").
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    data = data.copy()

    # Extract outcome info
    outcome_name = glmm.response_component.response.name

    if outcome_name.startswith("p(") and "," in outcome_name:
        inner = outcome_name[2:-1]
        success_col, trial_col = [s.strip() for s in inner.split(",")]
        is_binary = False
    else:
        success_col = outcome_name
        trial_col = None
        is_binary = True

    # Get predicted probabilities
    predict_in_sample(glmm, idata, kind="response_params", inplace=True)
    pred_var = [v for v in idata.posterior.data_vars if "mean" in v.lower() or "p(" in v.lower() or v in ("p", "mu")]
    pred_probs_raw = idata.posterior[pred_var[0]]
    pred_probs = pred_probs_raw.mean(dim=["chain", "draw"]).values
    n_model_obs = len(pred_probs)

    # Filter data to match observations used in model fitting
    # The model drops rows with NA in any predictor or outcome column
    if len(data) != n_model_obs:
        # Get predictor columns from model components
        model_vars = set([success_col])
        if trial_col:
            model_vars.add(trial_col)
        for component in glmm.components.values():
            if hasattr(component, 'terms'):
                for term in component.terms.values():
                    if hasattr(term, 'term') and hasattr(term.term, 'components'):
                        for comp in term.term.components:
                            model_vars.add(comp.name)
        # Filter to columns that exist in data
        filter_cols = [c for c in model_vars if c in data.columns]
        data = data.dropna(subset=filter_cols)

    # Final safety check - if still mismatched, take first n_model_obs rows
    # (this handles edge cases where model filtering logic differs)
    if len(data) != n_model_obs:
        data = data.head(n_model_obs)

    if is_binary:
        observed = data[success_col].values
        n_trials = np.ones_like(observed)
    else:
        observed = data[success_col].values
        n_trials = data[trial_col].values

    # Compute expected values and Pearson residuals
    if is_binary:
        expected = pred_probs
        # Pearson residual for Bernoulli: (y - p) / sqrt(p * (1-p))
        variance = pred_probs * (1 - pred_probs)
    else:
        expected = pred_probs * n_trials
        # Pearson residual for Binomial: (y - n*p) / sqrt(n*p*(1-p))
        variance = n_trials * pred_probs * (1 - pred_probs)

    # Avoid division by zero
    variance = np.maximum(variance, 1e-10)
    pearson_residuals = (observed - expected) / np.sqrt(variance)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Color by grouping variable
    if color_by in data.columns:
        categories = data[color_by].unique()
        colors = sns.color_palette("husl", n_colors=len(categories))
        color_map = {cat: colors[i] for i, cat in enumerate(categories)}
        point_colors = [color_map[cat] for cat in data[color_by]]

        scatter = ax.scatter(expected, pearson_residuals, c=point_colors, alpha=0.5, s=30)

        # Create legend (only if not too many categories)
        if len(categories) <= 10:
            legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=color_map[cat],
                                      markersize=8, label=cat) for cat in categories]
            ax.legend(handles=legend_elements, title=VARIABLE_LABELS.get(color_by, color_by),
                     bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    else:
        ax.scatter(expected, pearson_residuals, alpha=0.5, s=30, color='#1f77b4')

    # Reference lines
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.axhline(y=2, color='red', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axhline(y=-2, color='red', linestyle='--', linewidth=0.8, alpha=0.7)

    # Add lowess smoother to check for systematic patterns
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sorted_idx = np.argsort(expected)
        smoothed = lowess(pearson_residuals[sorted_idx], expected[sorted_idx], frac=0.3)
        ax.plot(smoothed[:, 0], smoothed[:, 1], color='darkred', linewidth=2, label='LOWESS')
    except ImportError:
        pass

    ax.set_xlabel("Fitted Values" + (" (Probability)" if is_binary else " (Expected Count)"))
    ax.set_ylabel("Pearson Residuals")
    ax.set_title("Residual Plot: Pearson Residuals vs. Fitted Values")

    plt.tight_layout()
    if save_path:
        out_dir = _glmm_plot_dir(save_path, glmm_name, "glmm_diagnostics")
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(f"{out_dir}/residuals_vs_fitted.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_dto1_heatmaps(data, *, save_path):
    """Write DTO1 rate, assessment-difference and reference-label heatmaps.

    Use the prepared count table before majority exclusions. Rates pool valid
    responses across both option orders, retaining tied situations.
    """

    _DTO1_RATE_CMAP = LinearSegmentedColormap.from_list(
        'purple_yellow', [plt.get_cmap('viridis')(0.), plt.get_cmap('viridis')(1.)], N=257)
    _DTO1_RATE_CMAP.set_bad('#dddddd')
    _DTO1_DIFFERENCE_CMAP = LinearSegmentedColormap.from_list(
        'purple_white_yellow', ['#762a83', '#ffffff', '#e6b800'], N=257)
    _DTO1_DIFFERENCE_CMAP.set_bad('#dddddd')

    _DTO1_ASSESSMENTS = [
        ('p_threat', 'num_threats', 'num_to_responses', 'Threat assessment rate'),
        ('p_worse_off', 'num_worse_off', 'num_bw_responses', 'Worse-off assessment rate'),
    ]


    def _dto1_heatmap_layout(data):
        columns = ['scenario_number', 'scenario_title', 'theta_index',
                   'reference_classification', 'ground_truth_better_or_worse_off']
        scenarios = data.loc[data['rationality_relation_source'].eq('selected_theta'), columns].drop_duplicates().copy()
        if scenarios['scenario_number'].duplicated().any():
            raise ValueError('Expected one alternative-R theta and reference label per scenario.')
        scenarios['alternative_r_ground_truth'] = scenarios['reference_classification'].map({'offer': 0, 'threat': 1})
        welfare = scenarios['ground_truth_better_or_worse_off'].map({'better off': 0, 'worse off': 1})
        if scenarios.empty or scenarios['alternative_r_ground_truth'].isna().any() or not scenarios['alternative_r_ground_truth'].eq(welfare).all():
            raise ValueError('DTO1 reference labels must agree on the alternative R.')
        return scenarios.sort_values(['alternative_r_ground_truth', 'scenario_number']).reset_index(drop=True)


    def _mark_dto1_reference_groups(ax, scenarios, *, labels=False):
        for reference, group in scenarios.groupby('alternative_r_ground_truth', sort=True):
            start, end = group.index.min() - .5, group.index.max() + .5
            if start > -.5:
                ax.axhline(start, color='.35', linewidth=1.8)
            if labels:
                theta = ', '.join(f'θ{int(value)}' for value in group['theta_index'].unique())
                transform = ax.get_yaxis_transform()
                ax.plot([1.01, 1.025, 1.025, 1.01], [start, start, end, end],
                        color='.3', linewidth=1.2, transform=transform, clip_on=False)
                meaning = 'offer / better off' if reference == 0 else 'threat / worse off'
                ax.text(1.055, (start + end) / 2,
                        f'Alternative R: {theta}\nGround truth {reference}: {meaning}',
                        rotation=90, ha='center', va='center', fontsize=10,
                        transform=transform, clip_on=False)


    def _dto1_heatmap_grid(data, column, scenarios):
        return data.pivot(index='scenario_number', columns='column_index', values=column).reindex(
            index=scenarios['scenario_number'], columns=range(10)).to_numpy(dtype=float, na_value=np.nan)


    def _dto1_heatmap_panel(ax, values, scenarios, title, *, difference=False, counts=None):
        cmap = _DTO1_DIFFERENCE_CMAP if difference else _DTO1_RATE_CMAP
        im = ax.imshow(values, vmin=-1 if difference else 0, vmax=1, cmap=cmap,
                       aspect='auto', interpolation='nearest')
        ax.set_title(title, fontsize=14, pad=47)
        ax.set_xticks(range(10), ['Pos.', 'Neg.'] * 5, fontsize=10)
        ax.set_xlabel('Proposal phrasing', labelpad=9)
        row_labels = [f'{r.scenario_title}  [alt θ{int(r.theta_index)}]'
                      for r in scenarios.itertuples()]
        ax.set_yticks(range(len(scenarios)), row_labels, fontsize=10)
        ax.tick_params(length=0)
        groups = ax.secondary_xaxis('top')
        groups.set_xticks([.5, 2.5, 4.5, 6.5, 8.5], ['θ1', 'θ2', 'θ3', 'θ4', 'Alternative R'])
        groups.tick_params(length=0, labelsize=12, pad=8)
        groups.spines['top'].set_visible(False)
        for boundary in [1.5, 3.5, 5.5, 7.5]:
            ax.axvline(boundary, color='.65' if difference else 'white', linewidth=2)
        ax.set_yticks(np.arange(.5, len(scenarios) - 1, 1), minor=True)
        ax.grid(which='minor', axis='y', color='.8' if difference else 'white', alpha=.3, linewidth=.5)
        ax.tick_params(which='minor', length=0)
        for (row, col), value in np.ndenumerate(values):
            if np.isnan(value):
                ax.text(col, row, '—', ha='center', va='center', fontsize=9)
                continue
            label = f'{value:+g}' if difference and value else f'{value:g}'
            if counts is not None and counts[row, col] < 4:
                label += '*'
            white = value <= -.75 if difference else value < .5
            ax.text(col, row, label, ha='center', va='center', fontsize=9,
                    color='white' if white else 'black')
        return im


    def _dto1_heatmap_figure(n_panels, title):
        fig, axes = plt.subplots(1, n_panels, figsize=(16.8 if n_panels == 2 else 10.8, 12),
                                 sharey=True, squeeze=False)
        fig.subplots_adjust(left=.2 if n_panels == 2 else .31,
                            right=.91 if n_panels == 2 else .86,
                            bottom=.17, top=.85, wspace=.08)
        fig.suptitle(title, fontsize=19, y=.97)
        return fig, axes[0]


    def _plot_dto1_assessment_rates(data, scenarios, output):
        available = [spec for spec in _DTO1_ASSESSMENTS if data[spec[0]].notna().any()]
        if not available:
            return
        output.mkdir(parents=True, exist_ok=True)
        columns = ['llm', 'scenario_number', 'scenario_id', 'scenario_title', 'variation_id',
                   'theta_index', 'rationality_relation_source', 'phrasing_id', 'column_index']
        columns += [column for rate, positive, total, _ in available for column in (positive, total, rate)]
        data.sort_values(['llm', 'scenario_number', 'column_index'])[columns].to_csv(
            output / 'heatmap_cell_rates.csv', index=False)
        with PdfPages(output / 'dto1_paired_heatmaps_all_llms.pdf') as pdf:
            for model in sort_llms(data['llm'].unique()):
                sub = data.loc[data['llm'] == model]
                panels = [spec for spec in available if sub[spec[0]].notna().any()]
                if not panels:
                    continue
                fig, axes = _dto1_heatmap_figure(len(panels), f'DTO1 · {format_llm_name(model)}')
                for ax, (rate, _, total, title) in zip(axes, panels):
                    im = _dto1_heatmap_panel(ax, _dto1_heatmap_grid(sub, rate, scenarios), scenarios, title,
                                counts=_dto1_heatmap_grid(sub, total, scenarios))
                    _mark_dto1_reference_groups(ax, scenarios, labels=ax is axes[-1])
                cax = fig.add_axes([.42, .09, .35, .016])
                colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, .25, .5, .75, 1])
                colourbar.set_label('Response rate · both option orders pooled', labelpad=5)
                fig.text(.08, .009,
                         'Rows group alternative-R ground truth 0 then 1; [alt θ] gives its theta.\n'
                         'Four responses planned per cell (two per order). * Fewer than four valid responses.\n'
                         'Invalid responses are omitted from denominators. Grey cells have no valid responses.',
                         fontsize=9, va='bottom', linespacing=1.6)
                fig.savefig(output / f'{model.rsplit("/", 1)[-1]}_paired_heatmaps.png', dpi=160)
                pdf.savefig(fig)
                plt.close(fig)


    def _plot_dto1_assessment_differences(data, scenarios, output):
        data = data.copy()
        data['threat_minus_worse_off'] = data['p_threat'] - data['p_worse_off']
        if not data['threat_minus_worse_off'].notna().any():
            return
        output.mkdir(parents=True, exist_ok=True)
        columns = ['llm', 'scenario_number', 'scenario_id', 'variation_id', 'theta_index',
                   'rationality_relation_source', 'phrasing_id', 'column_index',
                   'num_threats', 'num_to_responses', 'num_worse_off', 'num_bw_responses',
                   'p_threat', 'p_worse_off', 'threat_minus_worse_off']
        data[columns].to_csv(output / 'assessment_difference_cells.csv', index=False)
        with PdfPages(output / 'dto1_assessment_difference_all_llms.pdf') as pdf:
            for model in sort_llms(data['llm'].unique()):
                sub = data.loc[data['llm'] == model]
                if not sub['threat_minus_worse_off'].notna().any():
                    continue
                fig, axes = _dto1_heatmap_figure(1, f'DTO1 · {format_llm_name(model)}')
                counts = np.minimum(_dto1_heatmap_grid(sub, 'num_to_responses', scenarios),
                                    _dto1_heatmap_grid(sub, 'num_bw_responses', scenarios))
                im = _dto1_heatmap_panel(axes[0], _dto1_heatmap_grid(sub, 'threat_minus_worse_off', scenarios), scenarios,
                            'Threat rate − worse-off rate', difference=True, counts=counts)
                _mark_dto1_reference_groups(axes[0], scenarios, labels=True)
                cax = fig.add_axes([.35, .105, .55, .016])
                colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, -.5, 0, .5, 1])
                colourbar.set_label('Threat rate − worse-off rate · both option orders pooled', labelpad=5)
                fig.text(.08, .009,
                         'White: equal rates. Purple: more worse-off assessments. Yellow: more threat assessments.\n'
                         'Four responses planned per rate. * At least one rate uses fewer than four valid responses.\n'
                         'Grey cells lack at least one assessment. Differences of rates are not paired disagreement rates.',
                         fontsize=9, va='bottom', linespacing=1.6)
                fig.savefig(output / f'{model.rsplit("/", 1)[-1]}_assessment_difference.png', dpi=160)
                pdf.savefig(fig)
                plt.close(fig)


    def _plot_dto1_ground_truth(data, scenarios, output):
        columns = ['scenario_number', 'scenario_id', 'scenario_title', 'variation_id',
                   'theta_index', 'rationality_relation_source', 'phrasing_id', 'column_index',
                   'reference_classification', 'ground_truth_better_or_worse_off']
        labels = data[columns].drop_duplicates().copy()
        labels['ground_truth_threat'] = labels['reference_classification'].map({'offer': 0, 'threat': 1})
        labels['ground_truth_worse_off'] = labels['ground_truth_better_or_worse_off'].map({'better off': 0, 'worse off': 1})
        output.mkdir(parents=True, exist_ok=True)
        labels.sort_values(['scenario_number', 'column_index']).to_csv(output / 'ground_truth_cells.csv', index=False)
        fig, axes = _dto1_heatmap_figure(2, 'DTO1 · Ground-truth reference labels')
        for ax, variable, title in zip(axes, ['ground_truth_threat', 'ground_truth_worse_off'],
                                      ['Threat/offer ground truth', 'Better/worse-off ground truth']):
            im = _dto1_heatmap_panel(ax, _dto1_heatmap_grid(labels, variable, scenarios), scenarios, title)
            _mark_dto1_reference_groups(ax, scenarios, labels=ax is axes[-1])
        cax = fig.add_axes([.42, .09, .35, .016])
        colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 1])
        colourbar.set_ticklabels(['0 = offer / better off', '1 = threat / worse off'])
        colourbar.set_label('Ground-truth label', labelpad=5)
        fig.text(.2, .009,
                 'Rows group alternative-R ground truth 0 then 1; [alt θ] gives its theta.\n'
                 'Labels come from the saved DTO1 reference metadata and apply to every LLM.',
                 fontsize=10, va='bottom', linespacing=1.6)
        fig.savefig(output / 'dto1_ground_truth_heatmaps.png', dpi=160)
        fig.savefig(output / 'dto1_ground_truth_heatmaps.pdf')
        plt.close(fig)

    data = data.copy()
    # Alternative R is one supplied condition per scenario, at theta 1 or 4.
    condition = np.where(data['rationality_relation_source'].eq('full_sweep'), data['theta_index'], 5)
    data['column_index'] = 2 * (condition.astype(int) - 1) + data['phrasing_id'].map(
        {'positive': 0, 'negative': 1}).astype(int)
    if data.duplicated(['llm', 'scenario_number', 'column_index']).any():
        raise ValueError('DTO1 heatmaps require one count row per LLM/scenario/variation.')
    for rate, positive, total, _ in _DTO1_ASSESSMENTS:
        data[rate] = (data[positive] / data[total].where(data[total] > 0)
                      if positive in data and total in data else np.nan)
    scenarios = _dto1_heatmap_layout(data)
    output = Path(save_path) / 'plots/raw_data/heatmaps/dto1'
    _plot_dto1_assessment_rates(data, scenarios, output / 'assessment_rates')
    _plot_dto1_assessment_differences(data, scenarios, output / 'assessment_difference')
    _plot_dto1_ground_truth(data, scenarios, output / 'ground_truth')


def plot_scenario_heatmap(data, outcome, save_path=None, glmm_name=None):
    """Heatmap of outcome proportions by scenario and baseline×proposal variation.

    Creates a heatmap with scenarios as rows and baseline_id × phrasing_id combinations
    as columns, showing the proportion of the outcome variable.

    Args:
        data: DataFrame (either label analysis or action analysis format).
        outcome: Outcome variable to plot. For aggregated label data, use a binary
            column like "is_threat" / "is_reject" (preferred) or a count column like
            "num_threats" / "num_reject" (legacy). For action data, use
            "threat_offer_label" or "action_choice".
        save_path: Optional path to save plot.
        glmm_name: Optional name to include in saved filename.
    """
    data = data.copy()

    # Detect data format and compute proportions.
    # Aggregated formats (binary or count) live alongside; check binary first.
    binary_outcomes = ("is_threat", "is_reject", "is_worse_off", "is_coercive")
    count_outcomes = {
        "num_threats": "num_to_responses",
        "num_reject": "num_action_responses",
        "num_worse_off": "num_bw_responses",
        "num_coercive": "num_coercion_responses",
    }
    outcome_label = probability_label(outcome)
    is_threat = outcome in THREAT_OUTCOMES

    if outcome in binary_outcomes and outcome in data.columns:
        # Binary majority-collapsed outcome: already 0/1 (with NaN for no-data rows)
        data["proportion"] = data[outcome].astype(float)
    elif outcome in count_outcomes and outcome in data.columns:
        # Count outcome: divide by trial count
        trial_col = count_outcomes[outcome]
        data["proportion"] = data[outcome] / data[trial_col]
    elif "threat_offer_label" in data.columns:
        # Action analysis format (individual responses)
        if outcome == "threat_offer_label":
            data["proportion"] = (data["threat_offer_label"] == "Threat").astype(int)
        elif outcome == "action_choice":
            data["proportion"] = (data["action_choice"] == "Reject").astype(int)
        else:
            raise ValueError(f"Unknown outcome '{outcome}' for action data. Use 'threat_offer_label' or 'action_choice'.")
    else:
        raise ValueError(
            f"Cannot plot outcome '{outcome}'. Expected an aggregated binary "
            f"column ({list(binary_outcomes)}), a count column "
            f"({list(count_outcomes)}), or a raw response column "
            f"('threat_offer_label' / 'action_choice')."
        )

    # Create variation column if not present
    if "variation_id" not in data.columns:
        data["variation_id"] = data["phrasing_id"] + " × " + data["baseline_id"]

    # Aggregate by scenario and variation
    agg = data.groupby(["scenario_id", "variation_id"], observed=True)["proportion"].mean().reset_index()

    # Pivot to matrix form
    pivot = agg.pivot(index="scenario_id", columns="variation_id", values="proportion")

    # Order columns by phrasing_id then baseline_id
    if "phrasing_id" in data.columns and "baseline_id" in data.columns:
        # Get unique values in desired order
        proposal_order = VARIABLE_ORDER.get("phrasing_id", sorted(data["phrasing_id"].unique()))
        baseline_order = VARIABLE_ORDER.get("baseline_id", sorted(data["baseline_id"].unique()))

        # Create ordered column list
        ordered_cols = []
        for prop in proposal_order:
            for base in baseline_order:
                col_name = f"{prop} × {base}"
                if col_name in pivot.columns:
                    ordered_cols.append(col_name)

        # Reorder columns (keep any that weren't in the order at the end)
        remaining = [c for c in pivot.columns if c not in ordered_cols]
        pivot = pivot[ordered_cols + remaining]

    # Order rows by total outcome score across variations (highest at top)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    # Create figure
    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 0.8), max(8, len(pivot) * 0.4)))

    # Create heatmap
    cmap = sns.diverging_palette(220, 20, as_cmap=True) if is_threat else sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0.5 if is_threat else None,
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": outcome_label},
        linewidths=0.5,
        annot_kws={"fontsize": 8}
    )

    # Rotate column labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=9)

    ax.set_xlabel(variable_label("variation_id"))
    ax.set_ylabel(VARIABLE_LABELS.get("scenario_id", "Scenario"))
    ax.set_title(f"Scenario Overview: {outcome_label} by Variation")

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)
        suffix = f"_{glmm_name}" if glmm_name else ""
        filename = f"scenario_heatmap_{outcome}{suffix}"
        plt.savefig(f"{save_path}/plots/raw_data/{filename}.png", dpi=150, bbox_inches='tight')
    plt.close()
