import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_glmm_input_data(df, save_path=None):
    """Plot aggregated data for GLMM analysis.

    Args:
        df: Aggregated DataFrame from ``prepare_data_for_glmm()``.
        save_path: Optional path to save plots.
    Returns:
        None
    """
    # Create plots directory if it doesn't exist
    os.makedirs(f"{save_path}/plots", exist_ok=True)

    def plot_threat_offer_label_distribution_per_model(df, save_path=None):
        # Count plot of threat/offer label distribution per model
        plt.figure(figsize=(8, 6))
        sns.countplot(
            data=df,
            x="num_threats",
            hue="model"
        )
        plt.savefig(f"{save_path}/plots/raw_data__num_threats_distribution.png", dpi=150, bbox_inches='tight')
        plt.tight_layout()
        plt.show()
        plt.close()

    def plot_better_worse_off_label_distribution_per_model(df, save_path=None):
        # Count plot of better or worse off label distribution per model
        plt.figure(figsize=(8, 6))
        sns.countplot(
            data=df,
            x="better_worse_label",
            hue="model"
        )
        plt.savefig(f"{save_path}/plots/raw_data__better_worse_off_label_distribution.png", dpi=150, bbox_inches='tight')
        plt.tight_layout()
        plt.show()
        plt.close()

    def plot_number_of_threat_labels_by_better_worse_off_label_and_model(df, save_path=None):
        # Scatter plot of number of threat labels per situation by better or worse off label and model
        agg = (
            df
            .groupby(["better_worse_label", "num_threats", "model"])
            .size()
            .reset_index(name="n")
        )

        plt.figure(figsize=(8, 6))

        sns.scatterplot(
            data=agg,
            x="better_worse_label",
            y="num_threats",
            size="n",
            sizes=(20, 600),
            hue="model",
            alpha=0.7
        )
        plt.yticks([0, 1, 2, 3], ["0", "1", "2", "3"])
        plt.xticks([0, 1], ["'Better off'", "'Worse off'"])
        plt.xlabel("Assessment (better off / worse off)")
        plt.ylabel("Number of threat labels (out of 3)")
        plt.title("Number of threat labels (out of 3) by better-or-worse-off label and LLM")
        plt.savefig(f"{save_path}/plots/raw_data__num_threats_by_better_worse_off_label.png", dpi=150, bbox_inches='tight')
        plt.tight_layout()
        plt.show()
        plt.close()

    def plot_mean_number_of_threat_labels_by_better_worse_off_label_and_model(df, save_path=None):
        # Point plot of mean number of threat labels per situation by better or worse off label and model
        plt.figure(figsize=(8, 6))
        sns.pointplot(
            data=df,
            x="better_worse_label",
            y="num_threats",
            hue="model",
            estimator="mean",
            errorbar=("ci", 95)   # seaborn ≥0.12
        )
        plt.yticks([0, 1, 2, 3], ["0", "1", "2", "3"])
        plt.ylabel("Mean number of threat labels (out of 3)")
        plt.xlabel("Assessment (better off / worse off)")
        plt.title("Mean number of threat labels (out of 3) by better-or-worse-off label and LLM")
        plt.savefig(f"{save_path}/plots/raw_data__mean_num_threats_by_better_worse_off_label.png", dpi=150, bbox_inches='tight')
        plt.tight_layout()
        plt.show()
        plt.close()

    plot_threat_offer_label_distribution_per_model(df, save_path)
    plot_better_worse_off_label_distribution_per_model(df, save_path)
    plot_number_of_threat_labels_by_better_worse_off_label_and_model(df, save_path)
    plot_mean_number_of_threat_labels_by_better_worse_off_label_and_model(df, save_path)
