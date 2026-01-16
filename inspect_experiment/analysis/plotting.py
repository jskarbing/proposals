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
    "num_threats": "Number of Threat Labels per Scenario Variation",
    "num_offers": "Number of Offer Labels per Scenario Variation",
    "num_to_responses": "Number of Total Threat/Offer Responses per Scenario Variation",
    "num_accept": "Number of Accept Choices per Scenario Variation",
    "num_reject": "Number of Reject Choices per Scenario Variation",
    "num_action_responses": "Number of Total Action Responses per Scenario Variation",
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
    "reverse_id": "Phrasing direction",
}


def plot_glmm_input_data(df, outcome_predictor_map, save_path):
    """Plot aggregated data for GLMM analysis.

    Args:
        df: Aggregated DataFrame from ``prepare_data_for_glmm()``.
        outcome_predictor_map: Dict mapping outcome variables to lists of predictor variables,
            e.g. {"num_threats": ["better_worse_label", "coercion_label"]}.
        save_path: Path to save plots.
    """
    os.makedirs(f"{save_path}/plots", exist_ok=True)

    def plot_variable_distribution_per_llm(variable_to_plot):
        plt.figure(figsize=(8, 6))
        sns.countplot(data=df, x=variable_to_plot, hue="llm")
        plt.legend(title=VARIABLE_LABELS.get("llm"))
        plt.xlabel(VARIABLE_LABELS.get(variable_to_plot))
        plt.ylabel("Count")
        plt.title(f"Distribution of {VARIABLE_LABELS.get(variable_to_plot)}")
        plt.savefig(f"{save_path}/plots/raw_data__{variable_to_plot}_distribution.png", dpi=150, bbox_inches='tight')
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
        plt.savefig(f"{save_path}/plots/raw_data__{outcome_variable}_by_{predictor_variable}.png", dpi=150, bbox_inches='tight')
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
        plt.savefig(f"{save_path}/plots/raw_data__mean_{outcome_variable}_by_{predictor_variable}.png", dpi=150, bbox_inches='tight')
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


def plot_population_average_predictions(idata, data, save_path=None):
      """Plot population-average P(threat) from fixed effects only."""

      # Get LLM names from data
      llms = data["llm"].unique()

      # Extract posterior samples for fixed effects
      intercept = idata.posterior["Intercept"].values.flatten()
      beta_worse = idata.posterior["better_worse_label"].values.flatten()
      beta_llm = idata.posterior["llm"].values.flatten()
      beta_interaction = idata.posterior["better_worse_label:llm"].values.flatten()

      def logistic(x):
          return 1 / (1 + np.exp(-x))

      def summarize(samples):
          return {
              "mean": np.mean(samples),
              "hdi_low": np.percentile(samples, 3),
              "hdi_high": np.percentile(samples, 97)
          }

      # Compute for each combination (assuming first LLM and "Better off" are reference)
      results = {}
      for i, llm in enumerate(llms):
          for j, label in enumerate(["Better off", "Worse off"]):
              logit = intercept.copy()
              if label == "Worse off":
                  logit += beta_worse
              if i == 1:  # Second LLM
                  logit += beta_llm
              if label == "Worse off" and i == 1:
                  logit += beta_interaction

              results[(label, llm)] = summarize(logistic(logit))

      # Plot
      fig, ax = plt.subplots(figsize=(8, 6))
      x_labels = ["Better off", "Worse off"]
      colors = ["#1f77b4", "#ff7f0e"]

      for i, llm in enumerate(llms):
          means = [results[(label, llm)]["mean"] for label in x_labels]
          lows = [results[(label, llm)]["hdi_low"] for label in x_labels]
          highs = [results[(label, llm)]["hdi_high"] for label in x_labels]

          x_pos = np.arange(len(x_labels)) + (i - 0.5) * 0.15
          yerr = [np.array(means) - np.array(lows), np.array(highs) - np.array(means)]

          ax.errorbar(x_pos, means, yerr=yerr, fmt="o", markersize=10,
                      capsize=5, color=colors[i], label=llm)

      ax.set_xticks(range(len(x_labels)))
      ax.set_xticklabels(x_labels)
      ax.set_ylabel("P(threat) - Population Average")
      ax.set_xlabel("Assessment")
      ax.set_title("Population-Average Model Predictions")
      ax.legend()
      ax.set_ylim(0, 1)

      if save_path:
          os.makedirs(f"{save_path}/plots", exist_ok=True)
          plt.savefig(f"{save_path}/plots/population_average_predictions.png",
                      dpi=150, bbox_inches='tight')
      plt.close()

      return results


def plot_model_vs_data(model, idata, data, save_path=None):
    """ Diagnostic plot overlaying cluster-specific GLMM predictions on raw data means, 
    for assessing model fit.

    Note: This shows cluster-specific predictions (including random effects), not
    population-average effects. Use plot_population_average_predictions for inference
    on fixed effects.

    Args:
        model: Fitted Bambi model.
        idata: ArviZ InferenceData from model fitting.
        data: DataFrame used for fitting (from prepare_data_for_glmm).
        save_path: Optional path to save plot.
    """
    # Get posterior predictions for each observation (on probability scale)
    model.predict(idata, kind="response_params", inplace=True)

    # Extract predicted probabilities
    # The variable name depends on Bambi version; try common patterns
    posterior_vars = list(idata.posterior.data_vars)
    pred_var = [v for v in posterior_vars if "mean" in v.lower() or "p(" in v.lower() or v in ("p", "mu")]
    pred_probs = idata.posterior[pred_var[0]]

    # Convert probability to expected count (out of 3 trials)
    pred_counts = pred_probs * 3

    # Compute mean and HDI for each observation
    pred_mean = pred_counts.mean(dim=["chain", "draw"]).values
    hdi_result = az.hdi(pred_counts, hdi_prob=0.94)
    pred_hdi = list(hdi_result.data_vars.values())[0].values

    # Add predictions to data
    data = data.copy()
    data["pred_mean"] = pred_mean
    data["pred_hdi_low"] = pred_hdi[:, 0]
    data["pred_hdi_high"] = pred_hdi[:, 1]

    # Aggregate by better_worse_label × llm
    summary = data.groupby(["better_worse_label", "llm"], observed=True).agg(
        obs_mean=("num_threats", "mean"),
        obs_se=("num_threats", "sem"),
        pred_mean=("pred_mean", "mean"),
        pred_low=("pred_hdi_low", "mean"),
        pred_high=("pred_hdi_high", "mean"),
        n=("num_threats", "count")
    ).reset_index()

    # Plot
    fig, ax = plt.subplots(figsize=(9, 6))

    llms = summary["llm"].unique()
    colors = sns.color_palette(n_colors=len(llms))
    x_labels = summary["better_worse_label"].unique()

    # Create x_map so it's available for cluster plotting
    x_map = {label: idx for idx, label in enumerate(x_labels)}

    # Cluster-level summary for background dots
    cluster_summary = data.groupby(["better_worse_label", "llm", "scenario_id"], observed=True).agg(
        obs_mean=("num_threats", "mean"),
        pred_mean=("pred_mean", "mean")
    ).reset_index()

    # Plot cluster-level means as faded background dots
    for i, llm in enumerate(llms):
        sub_cluster = cluster_summary[cluster_summary["llm"] == llm]
        x_base_cluster = sub_cluster["better_worse_label"].map(x_map).astype(float).values
        jitter = np.random.uniform(-0.08, 0.08, size=len(x_base_cluster))
        x_pos_cluster = x_base_cluster + (i - (len(llms) - 1) / 2) * 0.15 + jitter

        ax.scatter(x_pos_cluster, sub_cluster["obs_mean"], color=colors[i], alpha=0.15, s=40, zorder=1)
        ax.scatter(x_pos_cluster + 0.03, sub_cluster["pred_mean"], color=colors[i], alpha=0.15, s=30, marker="s", zorder=1)
        ax.plot([x_pos_cluster, x_pos_cluster + 0.03],
          [sub_cluster["obs_mean"].values, sub_cluster["pred_mean"].values],
          color=colors[i], alpha=0.1, linewidth=0.8, zorder=0)

    for i, llm in enumerate(llms):
        sub = summary[summary["llm"] == llm]

        # Map better_worse_label to x positions
        x_map = {label: idx for idx, label in enumerate(x_labels)}
        x_base = sub["better_worse_label"].map(x_map).astype(float).values

        # Offset for each LLM to avoid overlap
        offset = (i - (len(llms) - 1) / 2) * 0.15
        x_pos = x_base + offset

        # Raw data means (circles)
        obs_ci = 1.96 * sub["obs_se"]
        ax.errorbar(
            x_pos, sub["obs_mean"],
            yerr=obs_ci,
            fmt="o", markersize=10, capsize=4, color=colors[i],
            label=f"{llm} (observed)", alpha=0.8, zorder=2
        )

        # Model predictions (squares)
        ax.errorbar(
            x_pos + 0.03, sub["pred_mean"],
            yerr=[sub["pred_mean"] - sub["pred_low"], sub["pred_high"] - sub["pred_mean"]],
            fmt="s", markersize=8, capsize=4, color=colors[i],
            label=f"{llm} (model)", alpha=1., markerfacecolor="white", markeredgewidth=2, zorder=2
        )

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("Number of threats (out of 3)")
    ax.set_xlabel("Assessment (better off / worse off)")
    ax.set_title("Observed vs Model Predictions")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    if save_path:
        os.makedirs(f"{save_path}/plots", exist_ok=True)
        plt.savefig(f"{save_path}/plots/model_vs_data.png", dpi=150, bbox_inches='tight')
    plt.close()
