import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import root_mean_squared_error
import matplotlib.pyplot as plt

from .labels import variable_label, term_label

def fit_random_forest(
    data: pd.DataFrame,
    cat_predictors: list[str],
    num_predictors: list[str],
    outcome: str,
    save_path: str | None = None
) -> tuple[Pipeline, dict, list[str]]:
    """Fit a random forest model and compute permutation importance.

    Args:
        data: DataFrame with predictors and outcome variable.
        cat_predictors: List of categorical predictor column names.
        num_predictors: List of numerical predictor column names.
        outcome: Name of the outcome column.
        save_path: Optional path to save plots and results.

    Returns:
        tuple: (fitted_pipeline, permutation_importances_dict, predictor_names)
    """
    predictors = cat_predictors + num_predictors
    X = data[predictors].copy()
    y = data[outcome].copy()

    print(f"\nFitting Random Forest with {len(X)} observations")
    print(f"Predictors: {predictors}")
    print(f"Outcome: {outcome}")

    # Create preprocessing pipeline
    transformers = []
    if cat_predictors:
        transformers.append(
            ('cat', OneHotEncoder(drop='first', handle_unknown='error', sparse_output=False), cat_predictors)
        )
    if num_predictors:
        transformers.append(
            ('num', 'passthrough', num_predictors)
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

    # Create and fit the random forest pipeline
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=500,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            oob_score=True,
            verbose=0
        ))
    ])

    print("\nFitting Random Forest model...")
    rf_pipeline.fit(X, y)
    print("Model fitted successfully!")

    # Get R² scores
    r2_score = rf_pipeline.score(X, y)
    oob_score = rf_pipeline.named_steps['regressor'].oob_score_
    print(f"Training R² score: {r2_score:.4f}")
    print(f"OOB R² score: {oob_score:.4f}")

    # Calculate permutation importance using sklearn
    print("\nCalculating permutation importance (R² decrease)...")
    print("(This may take a few moments...)")

    perm_result = permutation_importance(
        rf_pipeline, X, y,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    # Store sklearn results (R² decrease)
    sklearn_importances = {
        feature: {
            'r2_decrease_mean': perm_result.importances_mean[i],
            'r2_decrease_std': perm_result.importances_std[i]
        }
        for i, feature in enumerate(predictors)
    }

    # Calculate RMSE(predicted vs permuted) - R cforest style metric
    # This measures how much predictions change when a feature is permuted
    print("\nCalculating RMSE metric (R cforest style)...")

    baseline_predictions = rf_pipeline.predict(X)
    rmse_importances = {}
    rng = np.random.default_rng(seed=42)

    for feature in predictors:
        rmse_values = []
        for _ in range(10):
            X_permuted = X.copy()
            X_permuted[feature] = rng.permutation(X_permuted[feature].values)
            permuted_predictions = rf_pipeline.predict(X_permuted)
            rmse = root_mean_squared_error(baseline_predictions, permuted_predictions)
            rmse_values.append(rmse)

        rmse_importances[feature] = {
            'rmse_pred_vs_perm_mean': np.mean(rmse_values),
            'rmse_pred_vs_perm_std': np.std(rmse_values)
        }

    # Combine both metrics
    perm_importances = {}
    for feature in predictors:
        perm_importances[feature] = {
            **sklearn_importances[feature],
            **rmse_importances[feature]
        }

    # Sort by R² decrease (primary metric)
    sorted_features = sorted(perm_importances.keys(),
                            key=lambda x: perm_importances[x]['r2_decrease_mean'],
                            reverse=True)

    # Print results - BOTH metrics
    print("\n" + "="*80)
    print("Permutation Importance Results")
    print("="*80)
    print("\nMetric 1: Decrease in R² (sklearn standard)")
    print("-"*80)
    print(f"{'Feature':<25} {'Mean Importance':<20} {'Std':<10}")
    print("-"*80)
    for feature in sorted_features:
        mean_imp = perm_importances[feature]['r2_decrease_mean']
        std_imp = perm_importances[feature]['r2_decrease_std']
        print(f"{feature:<25} {mean_imp:>15.6f}     {std_imp:>10.6f}")

    print("\n" + "-"*80)
    print("\nMetric 2: RMSE(predicted vs permuted) - R cforest style")
    print("-"*80)
    print(f"{'Feature':<25} {'Mean RMSE':<20} {'Std':<10}")
    print("-"*80)
    for feature in sorted_features:
        mean_rmse = perm_importances[feature]['rmse_pred_vs_perm_mean']
        std_rmse = perm_importances[feature]['rmse_pred_vs_perm_std']
        print(f"{feature:<25} {mean_rmse:>15.6f}     {std_rmse:>10.6f}")
    print("="*80)

    # Create visualization with BOTH metrics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Prepare data for both metrics
    r2_means = [perm_importances[f]['r2_decrease_mean'] for f in sorted_features]
    r2_stds = [perm_importances[f]['r2_decrease_std'] for f in sorted_features]
    rmse_means = [perm_importances[f]['rmse_pred_vs_perm_mean'] for f in sorted_features]
    rmse_stds = [perm_importances[f]['rmse_pred_vs_perm_std'] for f in sorted_features]

    y_pos = np.arange(len(sorted_features))

    # Plot 1: R² decrease
    ax1.barh(y_pos, r2_means, xerr=r2_stds, align='center', alpha=0.7, capsize=5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([term_label(feature) for feature in sorted_features])
    ax1.invert_yaxis()  # Highest importance at top
    ax1.set_xlabel('Permutation Importance (decrease in R²)')
    ax1.set_title('Metric 1: Decrease in R²\n(sklearn standard)')
    ax1.grid(axis='x', alpha=0.3)

    # Plot 2: RMSE(predicted vs permuted)
    ax2.barh(y_pos, rmse_means, xerr=rmse_stds, align='center', alpha=0.7, capsize=5, color='coral')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([term_label(feature) for feature in sorted_features])
    ax2.invert_yaxis()  # Highest importance at top
    ax2.set_xlabel('RMSE(predicted vs permuted)')
    ax2.set_title('Metric 2: RMSE of predictions\n(R cforest style)')
    ax2.grid(axis='x', alpha=0.3)

    plt.suptitle(f'Random Forest ({variable_label(outcome)}): Permutation Importance of Predictors', fontsize=14, y=1.02)
    plt.tight_layout()

    # Save plot if save_path provided
    if save_path:
        plot_dir = f"{save_path}/plots"
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = f"{plot_dir}/rf_{outcome}_permutation_importance.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to {plot_path}")
        plt.close()

        # Save model summary to CSV
        summary_df = pd.DataFrame({
            'metric': ['training_r2', 'oob_r2'],
            'value': [r2_score, oob_score]
        })
        summary_path = f"{save_path}/rf_{outcome}_model_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Model summary saved to {summary_path}")

        # Save permutation importance results to CSV - BOTH metrics
        results_df = pd.DataFrame({
            'feature': sorted_features,
            'r2_decrease_mean': r2_means,
            'r2_decrease_std': r2_stds,
            'rmse_pred_vs_perm_mean': rmse_means,
            'rmse_pred_vs_perm_std': rmse_stds
        })
        csv_path = f"{save_path}/rf_{outcome}_permutation_importance.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"Permutation importance saved to {csv_path}")

    return rf_pipeline, perm_importances, predictors
