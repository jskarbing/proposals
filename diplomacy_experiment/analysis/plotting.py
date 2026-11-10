"""Plotting helpers for the diplomacy experiment.

GLMM-related plots are reused directly from
``scenarios_experiment.analysis.plotting`` (they take the cluster / grouping /
predictor variables as arguments, so they work for any data shape).

Raw-data plots are diplomacy-specific because the scenarios versions assume
``baseline_id × phrasing_id × tone_id`` factors and a ``scenario_id`` cluster
variable, which diplomacy doesn't have. The diplomacy raw-data plots cluster by
``game_id`` instead, and group by ``llm`` × ``role`` × ``perspective``.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scenarios_experiment.analysis.glmm import predict_in_sample
from scenarios_experiment.analysis.labels import (
    VARIABLE_LABELS, variable_label, probability_label, level_label,
)

# Re-export GLMM-related plots verbatim — they accept cluster / predictor /
# grouping variables as arguments and don't hard-code scenarios columns.
from scenarios_experiment.analysis.plotting import (  # noqa: F401
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_fleiss_kappa,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
    plot_welfare_fit,
    llm_palette,
    THREAT_OUTCOMES,
)
from scenarios_experiment.utils import format_llm_name, sort_llms


def plot_analysis_input_data(df, outcome_predictor_map, save_path):
    """Plot aggregated diplomacy data for GLMM analysis.

    Mirrors ``scenarios_experiment.analysis.plotting.plot_analysis_input_data``
    but skips the scenario-variation grids (no baseline/phrasing/tone factors
    here) and adds per-game distributions instead.

    Args:
        df: Long-format DataFrame from ``data_io.prepare_data_for_analysis``,
            with one row per (game × proposal × role × perspective).
        outcome_predictor_map: Dict mapping outcome variables to lists of
            predictor variables, e.g. ``{"is_threat": ["is_worse_off"]}``.
        save_path: Path to save plots under ``{save_path}/plots/raw_data/``.
    """
    df = df.copy()
    df['llm'] = df['llm'].map(format_llm_name)
    raw_dir = f"{save_path}/plots/raw_data"
    os.makedirs(raw_dir, exist_ok=True)

    def plot_variable_distribution_per_llm(var):
        os.makedirs(f"{raw_dir}/var_distributions", exist_ok=True)
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=var, hue="llm",
                      hue_order=sort_llms(df["llm"].unique()),
                      palette=llm_palette(df["llm"].unique()))
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        plt.xlabel(VARIABLE_LABELS.get(var, var))
        plt.ylabel("Count")
        plt.title(f"Distribution of {VARIABLE_LABELS.get(var, var)}")
        plt.savefig(f"{raw_dir}/var_distributions/{var}_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_outcome_by_predictor_and_llm(outcome, predictor):
        agg = (
            df.groupby([predictor, outcome, "llm"], observed=True)
              .size().reset_index(name="n")
              .rename(columns={"llm": VARIABLE_LABELS.get("llm")})
        )
        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=agg, x=predictor, y=outcome,
            size="n", sizes=(20, 600),
            hue=VARIABLE_LABELS.get("llm"),
            hue_order=sort_llms(agg[VARIABLE_LABELS.get("llm")].unique()),
            palette=llm_palette(agg[VARIABLE_LABELS.get("llm")].unique()),
            alpha=0.7,
        )
        y_min, y_max = int(df[outcome].min()), int(df[outcome].max())
        plt.yticks(range(y_min, y_max + 1))
        plt.xlabel(VARIABLE_LABELS.get(predictor, predictor))
        plt.ylabel(VARIABLE_LABELS.get(outcome, outcome))
        plt.title(f"{VARIABLE_LABELS.get(outcome, outcome)} by "
                  f"{VARIABLE_LABELS.get(predictor, predictor)} and LLM")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(f"{raw_dir}/{outcome}_by_{predictor}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_mean_outcome_by_predictor_and_llm(outcome, predictor):
        plt.figure(figsize=(8, 6))
        sns.pointplot(
            data=df, x=predictor, y=outcome, hue="llm",
            hue_order=sort_llms(df["llm"].unique()),
            palette=llm_palette(df["llm"].unique()),
            estimator="mean", errorbar=("ci", 95),
        )
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        plt.ylabel(f"Mean {VARIABLE_LABELS.get(outcome, outcome)}")
        plt.xlabel(VARIABLE_LABELS.get(predictor, predictor))
        plt.title(f"Mean {VARIABLE_LABELS.get(outcome, outcome)} by "
                  f"{VARIABLE_LABELS.get(predictor, predictor)} and LLM")
        plt.savefig(f"{raw_dir}/mean_{outcome}_by_{predictor}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_outcome_by_game(outcome):
        os.makedirs(f"{raw_dir}/by_game", exist_ok=True)
        plt.figure(figsize=(10, 6))
        sns.pointplot(
            data=df, x="game_id", y=outcome, hue="llm",
            hue_order=sort_llms(df["llm"].unique()),
            palette=llm_palette(df["llm"].unique()),
            estimator="mean", errorbar=("ci", 95), dodge=0.3, linestyle="none",
        )
        plt.xticks(rotation=45, ha="right")
        plt.ylabel(f"Mean {VARIABLE_LABELS.get(outcome, outcome)}")
        plt.xlabel(VARIABLE_LABELS.get("game_id", "Game"))
        plt.title(f"Mean {VARIABLE_LABELS.get(outcome, outcome)} by game and LLM")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title=VARIABLE_LABELS.get("llm"))
        plt.tight_layout()
        plt.savefig(f"{raw_dir}/by_game/{outcome}_by_game.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_outcome_by_role_and_perspective(outcome):
        os.makedirs(f"{raw_dir}/by_role_perspective", exist_ok=True)
        plt.figure(figsize=(8, 6))
        sns.pointplot(
            data=df, x="role", y=outcome, hue="perspective",
            estimator="mean", errorbar=("ci", 95), dodge=0.3, linestyle="none",
        )
        plt.ylabel(f"Mean {VARIABLE_LABELS.get(outcome, outcome)}")
        plt.xlabel(VARIABLE_LABELS.get("role", "Role"))
        plt.title(f"Mean {VARIABLE_LABELS.get(outcome, outcome)} by role and perspective")
        plt.tight_layout()
        plt.savefig(f"{raw_dir}/by_role_perspective/{outcome}_by_role_perspective.png", dpi=150, bbox_inches='tight')
        plt.close()

    all_outcomes = set(outcome_predictor_map)
    all_predictors = {p for ps in outcome_predictor_map.values() for p in ps}

    for var in all_outcomes | all_predictors:
        if var in df.columns:
            plot_variable_distribution_per_llm(var)

    for outcome, predictors in outcome_predictor_map.items():
        if outcome not in df.columns:
            continue
        for predictor in predictors:
            if predictor not in df.columns:
                continue
            plot_outcome_by_predictor_and_llm(outcome, predictor)
            plot_mean_outcome_by_predictor_and_llm(outcome, predictor)

    for outcome in all_outcomes:
        if outcome in df.columns:
            plot_outcome_by_game(outcome)
            plot_outcome_by_role_and_perspective(outcome)


def plot_mismatch_rates(table, save_path=None, filename=None, title=None,
                          y_label="Mismatch rate", facet_col="focal_role"):
    """Bar plot of mismatch rates per (LLM × role) from a mismatch-rate table.

    Expects a DataFrame as returned by ``metrics.calculate_binary_mismatch_rate``,
    with columns ``llm``, ``focal_role`` (or whatever ``facet_col`` is set to),
    ``n_valid``, ``mismatch_rate``. One bar per LLM, faceted by ``facet_col``.

    Args:
        table: Output of ``calculate_binary_mismatch_rate``.
        save_path: If given, saves under ``{save_path}/plots/raw_data/``.
        filename: Output filename stem (no extension).
        title: Suptitle.
        y_label: Y-axis label (e.g. "Discordance rate", "Disagreement rate").
        facet_col: Column to facet by (default ``focal_role``).
    """
    if table.empty:
        print(f"  (skipping mismatch plot: empty table)")
        return
    table = table.copy()
    table["llm_display"] = table["llm"].astype(str).map(format_llm_name)
    levels = sorted(table[facet_col].dropna().unique().tolist())
    n = len(levels)
    # One row order across facets, in LLM_ORDER, so the panels can be read against each
    # other and a model keeps the row it has in every other plot. Sorting each facet by
    # its own rate instead would also desynchronise the annotations from the bars, since
    # the shared y-axis takes its categories from whichever facet is drawn first.
    order = sort_llms(table["llm_display"].unique())
    pal = llm_palette(order)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False, sharey=True)
    for i, level in enumerate(levels):
        ax = axes[0, i]
        sub = (table[table[facet_col] == level]
               .set_index("llm_display").reindex(order))
        bars = ax.barh(order, sub["mismatch_rate"].fillna(0.0), alpha=0.75,
                       color=[pal[m] for m in order])
        for bar, (name, row) in zip(bars, sub.iterrows()):
            if pd.isna(row["mismatch_rate"]):
                continue
            ax.text(row["mismatch_rate"] + 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    f"{row['mismatch_rate']:.1%} (n={row['n_valid']:.0f})",
                    va="center", fontsize=8)
        ax.set_xlim(0, max(0.05, table["mismatch_rate"].max() * 1.25))
        ax.set_xlabel(y_label)
        ax.set_title(f"{variable_label(facet_col)}: {level_label(facet_col, level)}")
    # Once, not per facet: the axes share a y-axis, so an even number of facets would
    # invert it and invert it back, leaving LLM_ORDER reading bottom-up.
    axes[0, 0].invert_yaxis()
    if title:
        fig.suptitle(title, y=1.02, fontsize=11)
    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)
        fname = filename or "mismatch_rates"
        plt.savefig(f"{save_path}/plots/raw_data/{fname}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_binary_xy_by_llm(data, x, y, save_path=None,
                            filename=None, title=None,
                            facet="llm", value="proportion",
                            llm_order=None):
    """Joint distribution of two binary columns, faceted by LLM (or other col).

    For each LLM, draws a 2×2 heatmap of (x, y) cells. ``value='proportion'``
    annotates each cell with its share of the LLM's rows; ``value='count'``
    annotates with raw counts. NaN x/y values are dropped per cell.

    The diagonal (x == y) corresponds to agreement; off-diagonal to mismatch.

    Args:
        data: DataFrame with at least the columns ``x``, ``y``, ``facet``.
        x, y: Names of the two binary (0/1) columns to plot.
        save_path: If given, saves under ``{save_path}/plots/raw_data/``.
        filename: Output filename (no extension). Defaults to ``f"{y}_vs_{x}"``.
        title: Suptitle for the figure. Defaults to ``f"{y} vs {x}"``.
        facet: Column to facet by (default ``'llm'``).
        value: ``'proportion'`` or ``'count'`` for cell annotations.
        llm_order: Optional list defining facet ordering. Defaults to data order.
    """
    sub = data[[facet, x, y]].copy()
    sub = sub.dropna(subset=[x, y])
    sub[x] = sub[x].astype(int)
    sub[y] = sub[y].astype(int)
    if sub.empty:
        print(f"  (skipping {y} vs {x}: no rows with both values present)")
        return

    levels = list(llm_order) if llm_order is not None else list(pd.Categorical(sub[facet]).categories)
    levels = [l for l in levels if l in sub[facet].unique()] or list(sub[facet].unique())
    n = len(levels)
    ncols = min(n, 5)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows), squeeze=False)

    cmap = sns.color_palette("YlOrRd", as_cmap=True)
    for i, level in enumerate(levels):
        ax = axes[i // ncols, i % ncols]
        cell = sub[sub[facet] == level]
        n_total = len(cell)
        # 2x2 grid (x in rows, y in cols)
        grid = cell.groupby([y, x]).size().unstack(fill_value=0)
        grid = grid.reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        if value == "proportion":
            display = grid / n_total if n_total > 0 else grid
            fmt = ".2f"
            vmax = 1.0
        else:
            display = grid
            fmt = "d"
            vmax = display.values.max() if display.values.max() > 0 else 1
        sns.heatmap(
            display, ax=ax, annot=True, fmt=fmt, cmap=cmap,
            vmin=0, vmax=vmax, cbar=False,
            linewidths=0.5, annot_kws={"fontsize": 9},
        )
        ax.set_title(f"{format_llm_name(level)}\n(n={n_total})", fontsize=9)
        ax.set_xlabel(VARIABLE_LABELS.get(x, x), fontsize=8)
        ax.set_ylabel(VARIABLE_LABELS.get(y, y), fontsize=8)
        ax.invert_yaxis()  # so 0,0 is bottom-left, 1,1 is top-right

    # Hide any leftover axes
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].set_visible(False)

    fig.suptitle(title or f"{VARIABLE_LABELS.get(y, y)} vs {VARIABLE_LABELS.get(x, x)}",
                 y=1.02, fontsize=11)
    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)
        fname = filename or f"{y}_vs_{x}"
        plt.savefig(f"{save_path}/plots/raw_data/{fname}.png", dpi=150, bbox_inches='tight')
    plt.close()


def plot_game_heatmap(data, outcome, save_path=None):
    """Heatmap of outcome proportions by game and (role × perspective).

    Diplomacy analogue of ``scenarios_experiment.analysis.plotting
    .plot_scenario_heatmap``: rows are games, columns are role × perspective
    cells, values are the mean of ``outcome`` (a binary ``is_*`` column or a
    count column with a known total partner).

    Args:
        data: Long-format DataFrame from ``prepare_data_for_analysis``.
        outcome: Outcome to plot (e.g. ``"is_threat"``, ``"is_worse_off"``,
            ``"num_threats"``).
        save_path: Optional. Saved under ``{save_path}/plots/raw_data/``.
    """
    data = data.copy()

    binary_outcomes = ("is_threat", "is_worse_off", "is_coercive", "is_compliance_incentive")
    count_outcomes = {
        "num_threats": "num_to_responses",
        "num_worse_off": "num_bw_responses",
        "num_coercive": "num_coercion_responses",
        "num_compliance_incentive_yes": "num_compliance_incentive_responses",
    }
    outcome_label = probability_label(outcome)
    is_threat = outcome in THREAT_OUTCOMES

    if outcome in binary_outcomes and outcome in data.columns:
        data["proportion"] = data[outcome].astype(float)
    elif outcome in count_outcomes and outcome in data.columns:
        trial_col = count_outcomes[outcome]
        data["proportion"] = data[outcome] / data[trial_col]
    else:
        raise ValueError(
            f"Cannot plot outcome '{outcome}'. Expected a binary is_* column "
            f"({list(binary_outcomes)}) or a count column "
            f"({list(count_outcomes)})."
        )

    data["role_perspective"] = (
        data["role"].astype(str) + " × " + data["perspective"].astype(str)
    )
    agg = data.groupby(["game_id", "role_perspective"], observed=True)["proportion"].mean().reset_index()
    pivot = agg.pivot(index="game_id", columns="role_perspective", values="proportion")

    # Order rows by overall mean, descending
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.2),
                                    max(6, len(pivot) * 0.4)))
    cmap = sns.diverging_palette(220, 20, as_cmap=True) if is_threat \
        else sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap=cmap,
        center=0.5 if is_threat else None,
        vmin=0, vmax=1, ax=ax,
        cbar_kws={"label": outcome_label},
        linewidths=0.5, annot_kws={"fontsize": 9},
    )
    role_perspective_labels = [
        f"{level_label('role', role)} × {level_label('perspective', perspective)}"
        for role, perspective in (column.split(" × ", 1) for column in pivot.columns)
    ]
    ax.set_xticklabels(role_perspective_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=9)
    ax.set_xlabel(f"{variable_label('role')} × {variable_label('perspective')}")
    ax.set_ylabel(VARIABLE_LABELS.get("game_id", "Game"))
    ax.set_title(f"Game Overview: {outcome_label} by {variable_label('role')} × {variable_label('perspective')}")

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)
        plt.savefig(f"{save_path}/plots/raw_data/game_heatmap_{outcome}.png", dpi=150, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Coplayer-prediction model-based accuracy decomposition.
#
# Two plots per question type, computed from M_both's posterior:
#   1. plot_accuracy_decomposition: 4 stacked bars (prediction vs projection
#      x proposer vs recipient). Each bar split into a "shared" segment
#      (where s == p AND that shared answer is correct, model-implied
#      probability) and an "own" segment (where the bar's approach was
#      correct but the other approach was not). Total bar height equals
#      that approach's model-based accuracy. Reference line at the
#      marginal P(actual=1) for the slice ("always-1" rule's accuracy).
#
#   2. plot_disagreement_accuracy: 2 bars per question (proposer/recipient).
#      Conditional accuracy on the disagreement subset (rows where s != p).
#      Reference line at 0.5 (chance, since when s != p exactly one of the
#      two approaches is correct). Each bar annotated with the disagreement
#      rate and trial count for context.
#
# Probabilities are model-implied via Bambi's Model.predict with
# include_group_specific=True, so BLUPs are baked in. Equal-tailed intervals come
# from the posterior of the per-row predicted probability aggregated over the slice.
# ---------------------------------------------------------------------------


def predict_per_row_p_y1(model, idata, data):
    """Return fitted Bernoulli probabilities as (n_rows, chain * draw).

    Includes fitted random effects. ``data`` must match ``model.data`` in
    values, index and order; Bambi's categorical dtype conversions are allowed.
    This is an in-sample helper: subsets or new observations are not supported.
    Neither the supplied data nor inference data is modified.
    """
    if model.family.name != "bernoulli":
        raise ValueError("Per-row P(y=1) requires a Bernoulli model.")
    try:
        pd.testing.assert_frame_equal(
            data, model.data, check_dtype=False, check_categorical=False,
            check_exact=True,
        )
    except AssertionError as exc:
        raise ValueError(
            "Plotting data must match the fitted model's data in values, index "
            "and row order. Use the stored model.data for saved fits."
        ) from exc
    if len(data) != model.response_component.term.data.shape[0]:
        raise ValueError(
            "The fitted observation count differs from model.data; "
            "check for rows dropped during fitting."
        )

    new_idata = predict_in_sample(model, idata)
    parent = model.family.likelihood.parent
    pred_var = model.components[parent].alias or parent
    arr = new_idata.posterior[pred_var]
    # Bambi 0.15 names the observation dimension __obs__ for response parameters.
    expected_sizes = {
        "__obs__": len(data),
        "chain": idata.posterior.sizes["chain"],
        "draw": idata.posterior.sizes["draw"],
    }
    if dict(arr.sizes) != expected_sizes:
        raise ValueError(
            f"Unexpected probability dimensions: {dict(arr.sizes)}; "
            f"expected {expected_sizes}."
        )
    out = arr.stack(sample=("chain", "draw")).transpose("__obs__", "sample").values
    if not np.isfinite(out).all() or np.any((out < 0) | (out > 1)):
        raise ValueError("Predicted probabilities must be finite and between 0 and 1.")
    return out


def eti(samples, prob=0.95):
    """Equal-tailed credible interval (2.5th / 97.5th percentiles by default)."""
    lo, hi = np.percentile(samples, [(1 - prob) / 2 * 100,
                                     (1 + prob) / 2 * 100])
    return float(lo), float(hi)


def plot_coplayer_fit(summary, *, save_path, glmm_name):
    """Plot adjusted associations and replicated group rates from shared summaries."""
    from pathlib import Path

    root = Path(save_path) / 'glms' / glmm_name / 'plots'
    predictions = root / 'predictions'
    diagnostics = root / 'glmm_diagnostics'
    predictions.mkdir(parents=True, exist_ok=True)
    diagnostics.mkdir(exist_ok=True)
    effects, checks = summary['effects'], summary['checks']
    roles = ['proposer', 'recipient', 'Both']
    llms = [*sort_llms(effects.loc[effects.llm.ne('Overall'), 'llm'].unique()), 'Overall']
    names = [format_llm_name(llm) if llm != 'Overall' else 'Overall' for llm in llms]
    colours = llm_palette(llms[:-1])
    colours['Overall'] = '#222222'
    fig, axes = plt.subplots(len(summary['predictors']), 3,
                             figsize=(14, 4.5 * len(summary['predictors'])), squeeze=False)
    for row, predictor in enumerate(summary['predictors']):
        for column, role in enumerate(roles):
            ax = axes[row, column]
            selected = effects.loc[effects.predictor.eq(predictor) & effects.focal_role.eq(role)].set_index('llm')
            for y, llm in enumerate(llms):
                if llm not in selected.index:
                    continue
                item = selected.loc[llm]
                ax.hlines(y, item.change_pp_eti_lower, item.change_pp_eti_upper, color=colours[llm])
                ax.plot(item.change_pp_mean, y, 'o', color=colours[llm], markersize=4)
            ax.axvline(0, color='.6', linewidth=.7)
            ax.set_yticks(range(len(llms)), names)
            ax.invert_yaxis()
            ax.set_title(f'{role.capitalize()} · {"Own judgement" if predictor.endswith("_self") else "Predicted judgement"}')
            ax.set_xlabel('Change in P(other player labels 1), pp\nMean and 95% ETI')
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(variable_label(summary['outcome']))
    fig.tight_layout()
    fig.savefig(predictions / 'coplayer_effects.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    for view, frame in checks.groupby('view', sort=False):
        role_frames = [(role, frame.loc[frame.focal_role.eq(role)]) for role in roles[:2]]
        height = max(4, .27 * max(len(rows) for _, rows in role_frames) + 1.5)
        fig, axes = plt.subplots(1, 2, figsize=(14, height), squeeze=False)
        for ax, (role, rows) in zip(axes[0], role_frames):
            labels = []
            for y, (_, item) in enumerate(rows.iterrows()):
                parts = []
                for column in ('llm', 'coplayer_llm', 'game_id'):
                    if column in rows and pd.notna(item[column]):
                        value = item[column]
                        parts.append(format_llm_name(value) if column.endswith('llm') else str(value))
                if view == 'llm_role_assessments':
                    question = summary['outcome'].removesuffix('_actual_coplayer')
                    parts.append(f'S={int(item[question + "_self"])} P={int(item[question + "_predicted_coplayer"])}')
                if view == 'agreement_role':
                    parts.append('Self = prediction' if item.prediction_agrees_with_self else 'Self ≠ prediction')
                labels.append(' · '.join(parts) + f' (n={int(item.n)})')
                ax.hlines(y, item.predictive_lower_95_pct, item.predictive_upper_95_pct,
                          color='#6cb4ee', linewidth=2)
                ax.plot(item.fitted_pct_mean, y, 'o', color='#2878a5', markersize=3)
                ax.plot(item.observed_pct, y, 'x', color='black', markersize=4)
            ax.set_yticks(range(len(rows)), labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(-2, 102)
            ax.set_title(role.capitalize())
            ax.set_xlabel('Other-player positive judgements (%)')
            ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{variable_label(summary["outcome"])}\n'
                     'Blue: fitted mean and 95% predictive interval; ×: observed rate', fontsize=11)
        fig.tight_layout()
        fig.savefig(diagnostics / f'coplayer_predictive_{view}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)


def _save_path_glmm_comparison(save_path, filename):
    out_dir = os.path.join(save_path, "glms", "_comparisons")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, filename)


def plot_accuracy_decomposition(model, idata, data, question, save_path,
                                filename=None):
    """Stacked-bar accuracy decomposition for prediction vs projection.

    Computes, from M_both's posterior, the model-implied probability of each
    cell of {shared-right, projection-only-right, prediction-only-right}
    averaged over rows in each (role, focal_predictor) slice. Renders four
    bars (prediction-proposer, prediction-recipient, projection-proposer,
    projection-recipient) stacked into 'shared' (dark) and 'own' (light)
    segments. Equal-tailed credible intervals on total bar height. Reference line
    at the marginal P(actual=1) for the question type.

    Args:
        model: Fitted bambi Model object for M_both
            (``coplayer_combined_<question>``).
        idata: ArviZ InferenceData from M_both.
        data: DataFrame the model was fit on (after dropna), filtered to the
            question type.
        question: ``'is_threat'`` or ``'is_worse_off'``.
        save_path: Output root (top-level experiment save_path).
        filename: Optional output filename. Defaults to
            ``coplayer_family_<question>_accuracy_decomposition.png``.
    """
    self_var = f"{question}_self"
    pred_var = f"{question}_predicted_coplayer"
    outcome_var = f"{question}_actual_coplayer"

    pi = predict_per_row_p_y1(model, idata, data)  # (n_rows, n_samples)

    s = data[self_var].astype(int).to_numpy()
    p = data[pred_var].astype(int).to_numpy()
    role = data["focal_role"].to_numpy()

    # P(actual == target_i) per row, per draw.
    def hit_prob(target):
        target_col = target[:, None]
        return target_col * pi + (1 - target_col) * (1 - pi)

    p_a_eq_s = hit_prob(s)
    p_a_eq_p = hit_prob(p)

    same = (s == p)
    diff = ~same

    shared_right_contrib = same[:, None] * p_a_eq_s
    proj_only_contrib = diff[:, None] * p_a_eq_s
    pred_only_contrib = diff[:, None] * p_a_eq_p

    cells = {}
    for r in ("proposer", "recipient"):
        mask = (role == r)
        if mask.sum() == 0:
            continue
        cells[(r, "shared")] = shared_right_contrib[mask, :].mean(axis=0)
        cells[(r, "proj_only")] = proj_only_contrib[mask, :].mean(axis=0)
        cells[(r, "pred_only")] = pred_only_contrib[mask, :].mean(axis=0)

    bars = [
        (f"Prediction\n({level_label('role', 'proposer')})", cells.get(("proposer", "shared")),
         cells.get(("proposer", "pred_only"))),
        (f"Prediction\n({level_label('role', 'recipient')})", cells.get(("recipient", "shared")),
         cells.get(("recipient", "pred_only"))),
        (f"Projection\n({level_label('role', 'proposer')})", cells.get(("proposer", "shared")),
         cells.get(("proposer", "proj_only"))),
        (f"Projection\n({level_label('role', 'recipient')})", cells.get(("recipient", "shared")),
         cells.get(("recipient", "proj_only"))),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    SHARED_COLOR = "#3d3d6e"
    OWN_COLORS = {"pred": "#a3a3da", "proj": "#dabea3"}

    for i, (label, shared, own) in enumerate(bars):
        if shared is None or own is None:
            continue
        is_pred_bar = label.startswith("Prediction")
        own_color = OWN_COLORS["pred"] if is_pred_bar else OWN_COLORS["proj"]
        shared_mean = float(np.mean(shared))
        own_mean = float(np.mean(own))
        total = shared + own
        total_mean = float(np.mean(total))
        lo, hi = eti(total, prob=0.95)

        ax.bar(i, shared_mean, color=SHARED_COLOR, edgecolor="black",
               linewidth=0.6,
               label="Shared right (s == p)" if i == 0 else None)
        ax.bar(i, own_mean, bottom=shared_mean, color=own_color,
               edgecolor="black", linewidth=0.6,
               label=("Prediction-only right" if i == 0 else
                      ("Projection-only right" if i == 2 else None)))
        ax.errorbar(i, total_mean,
                    yerr=[[total_mean - lo], [hi - total_mean]],
                    fmt="none", color="black", capsize=4, linewidth=1.2)

    marginal_rate = float(data[outcome_var].mean())
    ax.axhline(marginal_rate, color="gray", linestyle="--", alpha=0.6,
               linewidth=1.0,
               label=f"Marginal P(actual=1) = {marginal_rate:.2f}")

    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy (model-implied)")
    ax.set_title(f"Prediction vs projection — accuracy decomposition "
                 f"({variable_label(question)})")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if filename is None:
        filename = (f"coplayer_family_{question}_"
                    f"accuracy_decomposition.png")
    out_path = _save_path_glmm_comparison(save_path, filename)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_disagreement_accuracy(model, idata, data, question, save_path,
                               filename=None):
    """Conditional-on-deviation accuracy plot.

    For each focal_role, restricts to rows where ``s != p`` (the model
    deliberately predicted something different from its own self-label) and
    plots the model-implied posterior of ``P(actual == p)`` averaged over
    those rows. Reference line at 0.5 (chance: when s != p, exactly one of
    {projection, prediction} matches actual, so chance is symmetric). Each
    bar annotated with the disagreement rate (the denominator).

    Args:
        model: Fitted bambi Model object for M_both
            (``coplayer_combined_<question>``).
        idata: ArviZ InferenceData from M_both.
        data: DataFrame the model was fit on (after dropna), filtered to the
            question type.
        question: ``'is_threat'`` or ``'is_worse_off'``.
        save_path: Output root.
        filename: Optional output filename.
    """
    self_var = f"{question}_self"
    pred_var = f"{question}_predicted_coplayer"

    pi = predict_per_row_p_y1(model, idata, data)  # (n_rows, n_samples)

    s = data[self_var].astype(int).to_numpy()
    p = data[pred_var].astype(int).to_numpy()
    role = data["focal_role"].to_numpy()

    p_col = p[:, None]
    p_a_eq_p = p_col * pi + (1 - p_col) * (1 - pi)

    deviation = (s != p)

    bar_data = []
    for r in ("proposer", "recipient"):
        slice_mask = (role == r) & deviation
        n_dev = int(slice_mask.sum())
        n_total = int((role == r).sum())
        if n_dev == 0:
            continue
        # Per-draw mean accuracy on the deviation subset
        acc_per_draw = p_a_eq_p[slice_mask, :].mean(axis=0)
        mean = float(np.mean(acc_per_draw))
        lo, hi = eti(acc_per_draw, prob=0.95)
        bar_data.append({
            "role": r, "mean": mean, "lo": lo, "hi": hi,
            "n_dev": n_dev, "n_total": n_total,
            "dev_rate": n_dev / n_total,
        })

    if not bar_data:
        print(f"  no deviation trials in {question}; skipping disagreement-accuracy plot")
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))

    BAR_COLOR = "#7878c0"
    xs = np.arange(len(bar_data))
    for i, b in enumerate(bar_data):
        ax.bar(i, b["mean"], color=BAR_COLOR, edgecolor="black", linewidth=0.6)
        ax.errorbar(i, b["mean"],
                    yerr=[[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]],
                    fmt="none", color="black", capsize=4, linewidth=1.2)
        annotation = (f"deviated {b['dev_rate']*100:.1f}% of trials\n"
                      f"(n={b['n_dev']}/{b['n_total']})")
        ax.text(i, max(b["hi"] + 0.04, 0.05), annotation,
                ha="center", va="bottom", fontsize=8)

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.7, linewidth=1.0,
               label="Chance (0.5)")

    ax.set_xticks(xs)
    ax.set_xticklabels([level_label("role", b["role"]) for b in bar_data])
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(prediction right | s ≠ p)")
    ax.set_title(f"Disagreement-trials accuracy ({variable_label(question)})")
    ax.legend(loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if filename is None:
        filename = (f"coplayer_family_{question}_"
                    f"disagreement_accuracy.png")
    out_path = _save_path_glmm_comparison(save_path, filename)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")
