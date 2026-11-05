"""Summarise saved per-LLM random effects and all pairwise differences.

Set the analysis folders and output CSV in the ``__main__`` block, then run this
file in the Bambi environment. Analysis folders are relative to each experiment
package's ``experiments/`` directory. Results are printed and the complete pairwise
table is written to the output CSV (replacing that CSV on reruns). Coefficients
and differences are on the log-odds scale. Pairwise differences use matched
posterior draws and a 95% ETI.
The CSV records A minus B at full numeric precision, with the source fit and ETI
probability for each row. Its default location is paper_assets/tables/pairwise_blups.csv.

The research questions concern variation across LLMs in baseline threat labelling
and in the worse-off/threat association. We therefore report every LLM pair for
each configured term, without selecting pairs by their observed estimates or
intervals. The comparisons use the joint hierarchical posterior, with its partial
pooling. See Gelman, Hill and Yajima (2012), doi:10.1080/19345747.2011.618213.
These are exploratory summaries; individual 95% ETIs are not simultaneous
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
TERMS = ("1|llm", "is_worse_off|llm")
ETI_PROB = 0.95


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
        tail = (1 - ETI_PROB) / 2
        lo, hi = np.quantile(diff, [tail, 1 - tail])
        rows.append({
            "a": str(a), "b": str(b), "median": float(np.median(diff)),
            "eti_low": float(lo), "eti_high": float(hi),
        })
    return rows


def print_pairwise(rows, term, label):
    print(f"\n{label} — {term} differences (log odds); {len(rows)} pairs")
    print(f"{'Comparison (A − B)':<85} {'median':>7} {f'{ETI_PROB:.0%} ETI':>20}  interval")
    for row in rows:
        lo, hi = row["eti_low"], row["eti_high"]
        verdict = "ETI excludes 0" if lo > 0 or hi < 0 else "ETI includes 0"
        comparison = f"{row['a']} − {row['b']}"
        print(f"{comparison:<85} {row['median']:>+7.2f}  [{lo:>+5.2f}, {hi:>+5.2f}]  {verdict}")


def write_pairwise_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "analysis", "source_fit", "term", "llm_a", "llm_b", "scale",
            "median_difference", "eti_low", "eti_high", "eti_probability",
            "eti_excludes_zero",
        ])
        writer.writeheader()
        writer.writerows(rows)


def main(scenarios_analysis, diplomacy_analysis, output_csv):
    """Read the selected analysis folders and export the complete pairwise table."""
    scenarios_dir = REPO_ROOT / "scenarios_experiment/experiments" / scenarios_analysis
    diplomacy_dir = REPO_ROOT / "diplomacy_experiment/experiments" / diplomacy_analysis
    analyses = {
        "Scenarios label_full": scenarios_dir / "label_full/results/label_full_results.nc",
        "Diplomacy self_label_recipient": diplomacy_dir / "self_label_recipient/results/self_label_recipient_results.nc",
        "Diplomacy self_label_proposer": diplomacy_dir / "self_label_proposer/results/self_label_proposer_results.nc",
    }
    for label, path in analyses.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing saved posterior for {label}: {path}. Check the selected analysis folder."
            )
    table_rows = []
    for label, path in analyses.items():
        idata = az.from_netcdf(path)
        try:
            for term in TERMS:
                arr = llm_draws(idata, term)
                tail = (1 - ETI_PROB) / 2
                summary = az.summary(arr, kind="stats", extend=False, stat_funcs={
                    'mean': np.mean,
                    'sd': lambda values: np.std(values, ddof=1),
                    'eti_lower': lambda values: np.quantile(values, tail),
                    'eti_upper': lambda values: np.quantile(values, 1 - tail),
                })
                print(f"\n{label} — {term}: per-LLM random-effect deviations (log odds)")
                print(summary.drop(columns="sd").sort_values("mean").to_string())
                rows = pairwise_summary(idata, term)
                print_pairwise(rows, term, label)
                for row in rows:
                    table_rows.append({
                        "analysis": label, "source_fit": str(path.relative_to(REPO_ROOT)),
                        "term": term, "llm_a": row["a"], "llm_b": row["b"],
                        "scale": "log_odds", "median_difference": row["median"],
                        "eti_low": row["eti_low"], "eti_high": row["eti_high"],
                        "eti_probability": ETI_PROB,
                        "eti_excludes_zero": row["eti_low"] > 0 or row["eti_high"] < 0,
                    })
        finally:
            idata.close()
    write_pairwise_csv(table_rows, output_csv)
    print(f"\nWrote {len(table_rows)} pairwise comparisons to {output_csv}")


if __name__ == "__main__":
    # Analysis folders relative to each experiment package's experiments/ directory.
    scenarios_analysis = "5_minimal_20260505/glms_3"
    diplomacy_analysis = "analysis/glms_5"
    output_csv = REPO_ROOT / "paper_assets/tables/pairwise_blups.csv"

    main(scenarios_analysis, diplomacy_analysis, output_csv)
