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

