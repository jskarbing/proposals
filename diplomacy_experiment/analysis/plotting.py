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
import pandas as pd
import seaborn as sns

# Re-export GLMM-related plots verbatim — they accept cluster / predictor /
# grouping variables as arguments and don't hard-code scenarios columns.
from scenarios_experiment.analysis.plotting import (  # noqa: F401
    VARIABLE_LABELS as _SCENARIOS_VARIABLE_LABELS,
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_fleiss_kappa,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
    _get_lab_color_map,
)
from scenarios_experiment.utils import format_llm_name


# Extend the scenarios labels with diplomacy-specific identifiers.
VARIABLE_LABELS = {
    **_SCENARIOS_VARIABLE_LABELS,
    "num_compliance_incentive_yes": "Number of Yes Compliance-Incentive Labels per Proposal",
    "num_compliance_incentive_no":  "Number of No Compliance-Incentive Labels per Proposal",
    "num_compliance_incentive_responses": "Number of Total Compliance-Incentive Responses per Proposal",
    "is_compliance_incentive": "P(compliance incentive)",
    "game_id":        "Game",
    "proposal_id":    "Proposal",
    "proposal_uid":   "Proposal (game × proposal)",
    "role":           "Role",
    "perspective":    "Perspective",
    "power":          "Power",
    "coplayer_llm":   "Coplayer LLM",
    "coplayer_power": "Coplayer Power",
    "focal_role":     "Focal Role",
}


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
        sns.countplot(data=df, x=var, hue="llm")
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
            hue=VARIABLE_LABELS.get("llm"), alpha=0.7,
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
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False, sharey=True)
    for i, level in enumerate(levels):
        ax = axes[0, i]
        sub = table[table[facet_col] == level].sort_values("mismatch_rate", ascending=False)
        ax.barh(sub["llm_display"], sub["mismatch_rate"], color="#d62728", alpha=0.75)
        for j, (_, row) in enumerate(sub.iterrows()):
            ax.text(row["mismatch_rate"] + 0.005, j,
                    f"{row['mismatch_rate']:.1%} (n={row['n_valid']})",
                    va="center", fontsize=8)
        ax.set_xlim(0, max(0.05, table["mismatch_rate"].max() * 1.25))
        ax.set_xlabel(y_label)
        ax.set_title(f"{facet_col}={level}")
        ax.invert_yaxis()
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

    binary_outcome_labels = {
        "is_threat":               "P(Threat)",
        "is_worse_off":            "P(Worse Off)",
        "is_coercive":             "P(Coercive)",
        "is_compliance_incentive": "P(Compliance Incentive)",
    }
    count_outcomes = {
        "num_threats":                  ("num_to_responses",                   "P(Threat)"),
        "num_worse_off":                ("num_bw_responses",                   "P(Worse Off)"),
        "num_coercive":                 ("num_coercion_responses",             "P(Coercive)"),
        "num_compliance_incentive_yes": ("num_compliance_incentive_responses", "P(Compliance Incentive)"),
    }

    if outcome in binary_outcome_labels and outcome in data.columns:
        data["proportion"] = data[outcome].astype(float)
        outcome_label = binary_outcome_labels[outcome]
    elif outcome in count_outcomes and outcome in data.columns:
        trial_col, outcome_label = count_outcomes[outcome]
        data["proportion"] = data[outcome] / data[trial_col]
    else:
        raise ValueError(
            f"Cannot plot outcome '{outcome}'. Expected a binary is_* column "
            f"({list(binary_outcome_labels)}) or a count column "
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
    cmap = sns.diverging_palette(220, 20, as_cmap=True) if "Threat" in outcome_label \
        else sns.color_palette("YlOrRd", as_cmap=True)
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap=cmap,
        center=0.5 if "Threat" in outcome_label else None,
        vmin=0, vmax=1, ax=ax,
        cbar_kws={"label": outcome_label},
        linewidths=0.5, annot_kws={"fontsize": 9},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=9)
    ax.set_xlabel("Role × Perspective")
    ax.set_ylabel(VARIABLE_LABELS.get("game_id", "Game"))
    ax.set_title(f"Game Overview: {outcome_label} by Role × Perspective")

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots/raw_data", exist_ok=True)
        plt.savefig(f"{save_path}/plots/raw_data/game_heatmap_{outcome}.png", dpi=150, bbox_inches='tight')
    plt.close()
