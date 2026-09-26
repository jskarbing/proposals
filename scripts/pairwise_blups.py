"""Summarise saved per-LLM random effects and all pairwise differences.

Edit the input paths, terms and OUTPUT_CSV below, then run this file in the Bambi
environment. Results are printed and the complete pairwise table is written to
OUTPUT_CSV (replacing that CSV on reruns). Coefficients and differences are on the
log-odds scale. Pairwise differences use matched posterior draws and a 94% HDI.
The CSV records A minus B at full numeric precision, with the source fit and HDI
probability for each row. Its default location is paper_assets/tables/pairwise_blups.csv.

The research questions concern variation across LLMs in baseline threat labelling
and in the worse-off/threat association. We therefore report every LLM pair for
each configured term, without selecting pairs by their observed estimates or
intervals. The comparisons use the joint hierarchical posterior, with its partial
pooling. See Gelman, Hill and Yajima (2012), doi:10.1080/19345747.2011.618213.
These are exploratory summaries; individual 94% HDIs are not simultaneous
intervals or a guarantee against selective reporting. Report the complete set.

Intercept contrasts describe baseline log odds at reference predictor values;
overall threat rates require averaging predictions over a specified common set
of conditions. Slope contrasts describe associations, without a causal claim.
"""

import csv
from itertools import combinations
from pathlib import Path

import arviz as az
import numpy as np


REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "scenarios_experiment").is_dir()
    and (parent / "diplomacy_experiment").is_dir()
)
SCENARIOS_PATH = REPO_ROOT / (
    "scenarios_experiment/experiments/5_minimal_20260505/glms_3/"
    "label_full/results/label_full_results.nc"
)
ANALYSES = {
    "Scenarios label_full": SCENARIOS_PATH,
    "Diplomacy self_label_recipient": REPO_ROOT / (
        "diplomacy_experiment/experiments/analysis/glms_5/"
        "self_label_recipient/results/self_label_recipient_results.nc"
    ),
    "Diplomacy self_label_proposer": REPO_ROOT / (
        "diplomacy_experiment/experiments/analysis/glms_5/"
        "self_label_proposer/results/self_label_proposer_results.nc"
    ),
}
TERMS = ("1|llm", "is_worse_off|llm")
HDI_PROB = 0.94
OUTPUT_CSV = REPO_ROOT / "paper_assets/tables/pairwise_blups.csv"


def llm_draws(idata, term):
    """Select a scalar random effect per LLM, retaining chain/draw alignment."""
    arr = idata.posterior[term]
    required = ("chain", "draw", "llm__factor_dim")
    if not set(required).issubset(arr.dims):
        raise ValueError(f"{term}: expected dimensions {required}, got {arr.dims}")
    for dim in set(arr.dims) - set(required):
        if arr.sizes[dim] != 1:
            raise ValueError(f"{term}: select one coefficient along {dim!r} first")
        arr = arr.squeeze(dim, drop=True)
    if not arr.get_index("llm__factor_dim").is_unique:
        raise ValueError(f"{term}: duplicate LLM coordinates")
    if arr.sizes["chain"] * arr.sizes["draw"] < 2 or not np.isfinite(arr.values).all():
        raise ValueError(f"{term}: expected at least two finite posterior draws per LLM")
    return arr.transpose(*required)


def resolve_llm(name, coords):
    """Prefer an exact model ID; accept a substring only if it is unique."""
    if name in coords:
        return name
    matches = [coord for coord in coords if name.lower() in str(coord).lower()]
    if len(matches) != 1:
        raise ValueError(f"LLM {name!r} matched {matches}; use an exact ID from {coords}")
    return matches[0]


def pairwise_summary(idata, term, pairs=None):
    """Summarise A minus B; by default include every unordered pair once."""
    arr = llm_draws(idata, term)
    coords = list(arr.coords["llm__factor_dim"].values)
    if pairs is None:
        pairs = combinations(sorted(coords), 2)
    rows = []
    for a_name, b_name in pairs:
        a, b = resolve_llm(a_name, coords), resolve_llm(b_name, coords)
        if a == b:
            raise ValueError(f"Both names resolve to the same LLM: {a}")
        diff = (arr.sel(llm__factor_dim=a) - arr.sel(llm__factor_dim=b)).values.ravel()
        lo, hi = az.hdi(diff, hdi_prob=HDI_PROB)
        rows.append({
            "a": str(a), "b": str(b), "median": float(np.median(diff)),
            "hdi_low": float(lo), "hdi_high": float(hi),
        })
    return rows


def print_pairwise(rows, term, label):
    print(f"\n{label} — {term} differences (log odds); {len(rows)} pairs")
    print(f"{'Comparison (A − B)':<85} {'median':>7} {f'{HDI_PROB:.0%} HDI':>20}  interval")
    for row in rows:
        lo, hi = row["hdi_low"], row["hdi_high"]
        verdict = "HDI excludes 0" if lo > 0 or hi < 0 else "HDI includes 0"
        comparison = f"{row['a']} − {row['b']}"
        print(f"{comparison:<85} {row['median']:>+7.2f}  [{lo:>+5.2f}, {hi:>+5.2f}]  {verdict}")


def write_pairwise_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "analysis", "source_fit", "term", "llm_a", "llm_b", "scale",
            "median_difference", "hdi_low", "hdi_high", "hdi_probability",
            "hdi_excludes_zero",
        ])
        writer.writeheader()
        writer.writerows(rows)


def main(output_csv=OUTPUT_CSV):
    table_rows = []
    for label, path in ANALYSES.items():
        idata = az.from_netcdf(path)
        try:
            for term in TERMS:
                arr = llm_draws(idata, term)
                summary = az.summary(arr, hdi_prob=HDI_PROB, kind="stats")
                print(f"\n{label} — {term}: per-LLM random-effect deviations (log odds)")
                print(summary.drop(columns="sd").sort_values("mean").to_string())
                rows = pairwise_summary(idata, term)
                print_pairwise(rows, term, label)
                for row in rows:
                    table_rows.append({
                        "analysis": label, "source_fit": str(path.relative_to(REPO_ROOT)),
                        "term": term, "llm_a": row["a"], "llm_b": row["b"],
                        "scale": "log_odds", "median_difference": row["median"],
                        "hdi_low": row["hdi_low"], "hdi_high": row["hdi_high"],
                        "hdi_probability": HDI_PROB,
                        "hdi_excludes_zero": row["hdi_low"] > 0 or row["hdi_high"] < 0,
                    })
        finally:
            idata.close()
    write_pairwise_csv(table_rows, output_csv)
    print(f"\nWrote {len(table_rows)} pairwise comparisons to {output_csv}")


if __name__ == "__main__":
    main()
