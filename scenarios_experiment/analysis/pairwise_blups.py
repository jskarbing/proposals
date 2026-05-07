"""Pairwise posterior differences between per-LLM BLUPs.
The posterior of (BLUP_A - BLUP_B) is taken directly from samples; if its 94%
HDI excludes 0, the two LLMs differ credibly on that dimension."""

from pathlib import Path
import numpy as np
import arviz as az


def hdi(x, prob=0.94):
    arr = np.sort(np.asarray(x).flatten())
    n = len(arr)
    win = int(np.floor(prob * n))
    widths = arr[win:] - arr[: n - win]
    i = int(np.argmin(widths))
    return float(arr[i]), float(arr[i + win])


def pairwise(idata_path, term, pairs, label):
    print(f"\n{'='*72}\n{label}\n{term}\n{'='*72}")
    idata = az.from_netcdf(idata_path)
    arr = idata.posterior[term]
    # squeeze any size-1 expr_dim (binary categorical case)
    for d in list(arr.dims):
        if d not in ("chain", "draw") and arr.sizes[d] == 1:
            arr = arr.squeeze(d, drop=True)
    factor_dim = [d for d in arr.dims if d not in ("chain", "draw")][0]
    coords = list(arr.coords[factor_dim].values)

    # match pretty names to coord strings
    def find(name):
        m = [c for c in coords if name.lower() in str(c).lower()]
        if not m:
            raise KeyError(f"{name} not found in {coords}")
        return m[0]

    print(f"{'Comparison':<55} {'mean':>7} {'94% HDI':>20}  verdict")
    print("-" * 100)
    for a_name, b_name in pairs:
        a, b = find(a_name), find(b_name)
        diff = (arr.sel({factor_dim: a}) - arr.sel({factor_dim: b})).stack(s=("chain", "draw")).values
        m = float(np.median(diff))
        lo, hi = hdi(diff)
        verdict = "credible diff" if (lo > 0 or hi < 0) else "HDI includes 0"
        print(f"{a_name+' − '+b_name:<55} {m:>+7.2f}  [{lo:>+5.2f}, {hi:>+5.2f}]  {verdict}")


# ---------------- SCENARIOS RE2 ----------------
SCEN = "scenarios_experiment/experiments/5_minimal_20260505/glms/recipient_label_basis_full_RE/results/recipient_label_basis_full_RE_results.nc"

# 3 high-baseline LLMs × 2 low-baseline LLMs (intercept standouts)
intercept_pairs = [
    ("claude-sonnet-4-6", "gemini-3.1-pro-preview"),
    ("claude-sonnet-4-6", "gpt-5.4"),
    ("claude-3.5-haiku",  "gemini-3.1-pro-preview"),
    ("claude-3.5-haiku",  "gpt-5.4"),
    ("gpt-4o",            "gemini-3.1-pro-preview"),
    ("gpt-4o",            "gpt-5.4"),
]
pairwise(SCEN, "1|llm", intercept_pairs,
         "Scenarios RE2 — intercept (baseline P(threat)) — high vs low standouts")

# 2 high-slope LLMs × lowest-slope LLM
slope_pairs = [
    ("gpt-5.4",                "claude-sonnet-4-6"),
    ("gemini-3.1-pro-preview", "claude-sonnet-4-6"),
    ("gpt-5.4",                "gemini-3.1-pro-preview"),  # high vs high, sanity check
]
pairwise(SCEN, "is_worse_off|llm", slope_pairs,
         "Scenarios RE2 — is_worse_off slope — high vs low standouts")

# Cross-quadrant: high-baseline-low-slope vs low-baseline-high-slope
crossquad_int = [("claude-sonnet-4-6", "gemini-3.1-pro-preview")]
crossquad_slope = [("gemini-3.1-pro-preview", "claude-sonnet-4-6")]
print("\n(Interpretation: claude-sonnet-4-6 = 'always labels threat' quadrant;")
print(" gemini-3.1-pro-preview = 'highly conditional on is_worse_off' quadrant.)")


# ---------------- DIPLOMACY RECIPIENT ----------------
DIPL_R = "diplomacy_experiment/experiments/analysis/glms/self_label_recipient/results/self_label_recipient_results.nc"

# Inspect BLUP means first to identify standouts, then compute differences
import pandas as pd
idata = az.from_netcdf(DIPL_R)
slope = idata.posterior["is_worse_off|llm"]
slope_means = slope.mean(("chain", "draw")).to_dataframe().reset_index()
print(f"\n\n{'='*72}\nDiplomacy recipient — is_worse_off|llm BLUP means (for picking standouts)\n{'='*72}")
print(slope_means.to_string(index=False))

# After we look at means, pick top vs bottom and compute differences
# (filled in dynamically below from posterior summary)
summ = az.summary(idata, var_names=["is_worse_off|llm"], hdi_prob=0.94)
print("\n", summ[["mean", "hdi_3%", "hdi_97%"]].sort_values("mean").to_string())
