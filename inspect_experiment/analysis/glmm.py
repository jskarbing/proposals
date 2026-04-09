import os
from dataclasses import dataclass
import cloudpickle
import pandas as pd
import bambi as bmb
import arviz as az
import numpy as np

from ..utils import format_llm_name, sort_llms


@dataclass
class GLMMResult:
    glmm: bmb.Model
    idata: az.InferenceData

def fit_bayesian_glmm(data, formula, save_path=None, glmm_name="glmm"):
    """Fit a Bayesian GLMM using Bambi.

    Args:
        data: DataFrame with aggregated data prepared for analysis.
        formula: Bambi formula string. If None, uses FULL_FORMULA.
        save_path: Path to save results.
        glmm_name: Name for saved files (e.g., "full", "reduced").

    Returns:
        GLMMResult with model and idata.
    """

    glmm = bmb.Model(formula, data=data, family="binomial", dropna=True)

    print(f"\n{'='*70}")
    print(f"Fitting glmm: {glmm_name}")
    print(f"Formula: {formula}")
    print(f"{'='*70}")
    print(glmm)

    # Fit the GLMM (log_likelihood needed for LOO glmm comparison)
    idata = glmm.fit(
        draws=5000,
        tune=3000,
        chains=4,
        target_accept=0.85,
        random_seed=42,
        idata_kwargs={"log_likelihood": True},
    )

    # Save results
    if save_path:
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        output_path = f"{save_path}/glmm_results/{glmm_name}_results.nc"
        idata.to_netcdf(output_path)
        print(f"GLMM idata saved to {output_path}")
        glmm_path = f"{save_path}/glmm_results/{glmm_name}_model.pkl"
        with open(glmm_path, "wb") as f:
            cloudpickle.dump(glmm, f)
        print(f"GLMM saved to {glmm_path}")

    return GLMMResult(glmm=glmm, idata=idata)


def compare_glmms(glmm_dict, save_path=None, data=None):
    """Compare multiple fitted GLMMs using LOO-CV and WAIC.

    Args:
        glmm_dict: Dict of {glmm_name: idata} pairs.
        save_path: Path to save comparison results.
        data: Optional DataFrame with scenario_id column for diagnostics.

    Returns:
        Tuple of (loo_comparison, waic_comparison) DataFrames, or None if comparison not possible.
    """
    print("\n" + "="*70)
    print("GLMM Comparison")
    print("="*70)

    # Check that all models have the same number of observations
    obs_counts = {}
    for model_name, idata in glmm_dict.items():
        # Get observation count from log_likelihood shape
        if "log_likelihood" in idata:
            ll_var = list(idata.log_likelihood.data_vars)[0]
            n_obs = idata.log_likelihood[ll_var].shape[-1]
        else:
            n_obs = "unknown"
        obs_counts[model_name] = n_obs

    unique_counts = set(obs_counts.values())
    if len(unique_counts) > 1:
        print("\nWARNING: Models have different numbers of observations - cannot compare with LOO-CV.")
        print("  Observation counts by model:")
        for model_name, n_obs in obs_counts.items():
            print(f"    {model_name}: {n_obs}")
        print("\n  This typically happens when models use different predictors with different NA patterns.")
        print("  To enable comparison, pre-filter data to remove NAs from all predictor columns before fitting.")
        return None, None

    # LOO-CV comparison
    print("\nLOO-CV Comparison:")
    loo_comparison = az.compare(glmm_dict, ic="loo")
    print(loo_comparison)

    # Check for problematic Pareto k values
    print("\n" + "-"*70)
    print("LOO Diagnostics (Pareto k values):")
    print("-"*70)

    for model_name, idata in glmm_dict.items():
        loo_result = az.loo(idata, pointwise=True)
        pareto_k = loo_result.pareto_k.values
        n_total = len(pareto_k)

        # Distribution summary
        n_good = (pareto_k < 0.5).sum()
        n_moderate = ((pareto_k >= 0.5) & (pareto_k <= 0.7)).sum()
        n_problematic = (pareto_k > 0.7).sum()
        problematic_mask = pareto_k > 0.7

        print(f"\n{model_name}:")
        print(f"  Pareto k distribution:")
        print(f"    k < 0.5 (good):       {n_good:3d} ({n_good/n_total:5.1%})")
        print(f"    0.5 ≤ k ≤ 0.7 (ok):   {n_moderate:3d} ({n_moderate/n_total:5.1%})")
        print(f"    k > 0.7 (problematic): {n_problematic:3d} ({n_problematic/n_total:5.1%})")
        print(f"  Summary: median={np.median(pareto_k):.3f}, max={np.max(pareto_k):.3f}")

        if n_problematic > 0:
            problematic_idx = np.where(problematic_mask)[0]
            problematic_k = pareto_k[problematic_mask]

            if data is not None and 'scenario_id' in data.columns:
                scenario_ids = data['scenario_id'].iloc[problematic_idx].values
                variation_ids = data['variation_id'].iloc[problematic_idx].values if 'variation_id' in data.columns else [None] * len(problematic_idx)
                llms = data['llm'].iloc[problematic_idx].values if 'llm' in data.columns else [None] * len(problematic_idx)
                print(f"  Problematic observations:")
                for idx, sid, vid, llm, k in zip(problematic_idx, scenario_ids, variation_ids, llms, problematic_k):
                    parts = [f"scenario_id={sid}"]
                    if vid is not None:
                        parts.append(f"variation_id={vid}")
                    if llm is not None:
                        parts.append(f"llm={llm}")
                    print(f"    Index {idx}: {', '.join(parts)}, k={k:.3f}")
            else:
                print(f"  Problematic observation indices and k values:")
                for idx, k in zip(problematic_idx, problematic_k):
                    print(f"    Index {idx}: k={k:.3f}")

            # Guidance message for problematic observations
            if n_problematic <= 0.05 * n_total:
                print(f"  → Only {n_problematic/n_total:.1%} of observations have k > 0.7.")
                print(f"    This is few enough that LOO is probably still directionally valid.")
                print(f"    Interpret with caution for these specific observations.")
            else:
                print(f"  → {n_problematic/n_total:.1%} of observations have k > 0.7.")
                print(f"    Consider relying on WAIC (shown below) which is more robust in these cases.")

        # Guidance for moderate values
        if n_moderate > 0.2 * n_total:
            print(f"  → Note: {n_moderate/n_total:.1%} of observations are in the 0.5-0.7 range.")
            print(f"    This adds some uncertainty to LOO estimates but is usually acceptable.")
            if n_problematic == 0:
                print(f"    Since no observations exceed 0.7, LOO should still be reliable.")

    # WAIC comparison
    print("\n" + "-"*70)
    print("WAIC Comparison (more robust when Pareto k > 0.7):")
    print("-"*70)
    waic_comparison = az.compare(glmm_dict, ic="waic")
    print(waic_comparison)

    # Save results
    if save_path:
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)

        # Combine LOO and WAIC into a single DataFrame
        loo_comparison_labelled = loo_comparison.copy()
        loo_comparison_labelled['ic'] = 'loo'
        waic_comparison_labelled = waic_comparison.copy()
        waic_comparison_labelled['ic'] = 'waic'
        combined = pd.concat([loo_comparison_labelled, waic_comparison_labelled])

        comparison_path = f"{save_path}/glmm_results/glmm_comparison.csv"
        combined.to_csv(comparison_path)
        print(f"\nModel comparison saved to {comparison_path}")

    return loo_comparison, waic_comparison

def summarise_glmm_results(idata, save_path=None):
    """Print a summary of the fitted GLMM results.

    Args:
        idata: arviz.InferenceData with posterior samples.
        save_path: Path to save the result summary.
    """
    print("\n" + "="*70)
    print("GLMM Results Summary")
    print("="*70)

    fixed_var_names = [v for v in idata.posterior.data_vars if '_sigma' not in v and '|' not in v]
    random_var_names = [v for v in idata.posterior.data_vars if '_sigma' in v]

    # Get summary statistics
    fx_summary = az.summary(idata, var_names=fixed_var_names)
    print("\nFixed Effects (log-odds scale):")
    print(fx_summary)

    # Random effects variance
    print("\nRandom Effects:")
    re_summary = az.summary(idata, var_names=random_var_names)
    print(re_summary)

    # Diagnostics
    print("\nConvergence Diagnostics:")
    print(f"  Check r_hat values above - should be < 1.01")
    print(f"  Check ess_bulk values - should be > 400")

    summary = az.summary(idata, var_names=fixed_var_names + random_var_names)

    #Print to file
    if save_path:
        # Create glmm results directory if it doesn't exist
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        # Save the result summary
        output_path = f"{save_path}/glmm_results_table.csv"
        summary[['mean', 'sd', 'hdi_3%', 'hdi_97%']].round(3).to_csv(output_path)
        print(f"Result summary saved to {output_path}")

    return summary

def load_glmm_results(nc_path):
    """Load saved GLMM and its inference data.

    Returns:
        GLMMResult with model and idata.
    """
    idata = az.from_netcdf(nc_path)
    expected_suffix = "_results.nc"
    if not nc_path.endswith(expected_suffix):
        raise ValueError(
            f"Expected 'nc_path' to end with '{expected_suffix}', got: {nc_path!r}"
        )
    glmm_path = nc_path[: -len(expected_suffix)] + "_model.pkl"
    with open(glmm_path, "rb") as f:
        glmm = cloudpickle.load(f)
    return GLMMResult(glmm=glmm, idata=idata)
