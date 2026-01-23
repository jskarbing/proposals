import os
from dataclasses import dataclass
import cloudpickle
import pandas as pd
import bambi as bmb
import arviz as az
import numpy as np


@dataclass
class GLMMResult:
    glmm: bmb.Model
    idata: az.InferenceData

def prepare_data_for_glmm(): #Temporary fix bc pickle cant deal with the function not existing when loading a glmm that was created when it did.
    pass

def fit_bayesian_glmm(data, formula, save_path=None, glmm_name="glmm"):
    """Fit a Bayesian GLMM using Bambi.

    Args:
        data: DataFrame with prepared GLMM data.
        formula: Bambi formula string. If None, uses FULL_FORMULA.
        save_path: Path to save results.
        glmm_name: Name for saved files (e.g., "full", "reduced").

    Returns:
        GLMMResult with model and idata.
    """

    glmm = bmb.Model(formula, data=data, family="binomial")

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


def compare_glmms(glmm_dict, save_path=None):
    """Compare multiple fitted GLMMs using LOO-CV.

    Args:
        glmm_dict: Dict of {glmm_name: idata} pairs.
        save_path: Path to save comparison results.

    Returns:
        loo_comparison DataFrame.
    """
    print("\n" + "="*70)
    print("GLMM Comparison")
    print("="*70)

    # LOO-CV comparison
    print("\nLOO-CV Comparison:")
    loo_comparison = az.compare(glmm_dict, ic="loo")
    print(loo_comparison)

    # Save results
    if save_path:
        os.makedirs(f"{save_path}/glmm_results", exist_ok=True)
        loo_path = f"{save_path}/glmm_results/glmm_comparison_loo.csv"
        loo_comparison.to_csv(loo_path)
        print(f"\nLOO comparison saved to {loo_path}")

    return loo_comparison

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
