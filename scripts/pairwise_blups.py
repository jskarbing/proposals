r"""Compare LLMs' probability-scale effects from the selected saved DTO/Diplomacy fits.

Run in the Bambi environment, supplying one --fit per saved posterior::

    python -m scripts.pairwise_blups \
        --fit "Stripped welfare" /path/to/label_stripped_results.nc is_worse_off \
        --output-csv /path/to/pairwise_effects.csv

Contrast kinds are is_worse_off, stated_worse_off, theta and R. Each posterior
requires its adjacent saved model and welfare prediction grid, or the analysis
folder's run_output_data/theta_subset.csv or R_subset.csv for strategic fits.
Both historical and current model names work when their actual paths are given.
Relative paths are interpreted from the working directory. No models are fitted.
The requested output CSV is replaced on reruns.
Each row reports LLM A's effect minus LLM B's effect in percentage points, using
matched posterior draws, a posterior median and an individual 95% ETI.

Welfare contrasts use each fit's saved common welfare prediction grid. Theta/R
contrasts use the full saved design subsets, including majority ties excluded
from fitting. Predictions include fitted group effects. Scenario and phrasing
pairs receive equal weight within each LLM. R contrasts compare the two actual
versions at the same theta, from theoretically better off to worse off, including
both source directions. Theta contrasts are 1→2, 2→3, 3→4 and 1→4.

Every LLM pair is reported within each fit/contrast; draws from different fits
are never subtracted. DTO1/DTO2 observed-welfare and Diplomacy welfare contrasts
describe associations. DTO3 supplied-welfare and DTO1 theta/R contrasts describe
the corresponding interventions. Individual intervals are not simultaneous
intervals or an overall significance test; retain the complete comparison table.

``summarise_random_effects`` retains the historical log-odds coefficient report.
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr


REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "scenarios_experiment").is_dir()
    and (parent / "diplomacy_experiment").is_dir()
)
sys.path.insert(0, str(REPO_ROOT))

from scenarios_experiment.analysis.glmm import load_glmm_results
from scenarios_experiment.analysis.strategic_variations import _probability_draws

TERMS = ("1|llm", "is_worse_off|llm")
ETI_PROB = 0.95


def source_path(path):
    """Record repository-relative provenance where possible, otherwise absolute."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def llm_draws(idata, term):
    """Select a scalar posterior quantity per LLM, retaining chain/draw alignment."""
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


def print_pairwise(rows, term, label, scale="log odds"):
    print(f"\n{label} — {term} differences ({scale}); {len(rows)} pairs")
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
            "eti_excludes_zero", "prediction_draws",
        ])
        writer.writeheader()
        writer.writerows(rows)


def summarise_random_effects(scenarios_analysis, diplomacy_analysis, output_csv):
    """Export log-odds differences from historical random-LLM specifications."""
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
                        "analysis": label, "source_fit": source_path(path),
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


def effect_draws(result, data, kind, prediction_draws=2000):
    """Return matched probability-effect draws for each LLM and contrast."""
    if kind == "theta":
        predictor = "theta_idx"
        contrasts = [(1, 2, "theta_1_to_2"), (2, 3, "theta_2_to_3"),
                     (3, 4, "theta_3_to_4"), (1, 4, "theta_1_to_4")]
    elif kind == "R":
        predictor = "R_worse"
        contrasts = [(0, 1, "R_better_to_worse")]
    elif kind in ("is_worse_off", "stated_worse_off"):
        predictor = kind
        contrasts = [(0, 1, f"{kind}_better_to_worse")]
    else:
        raise ValueError(f"Unknown contrast kind: {kind}")

    data = data.reset_index(drop=True).copy()
    for column in data:
        if column in result.glmm.data and isinstance(result.glmm.data[column].dtype, pd.CategoricalDtype):
            data[column] = pd.Categorical(data[column], dtype=result.glmm.data[column].dtype)
    probabilities, selection = _probability_draws(result, data, prediction_draws)
    llms = sorted(data['llm'].unique().tolist())
    keys = ['llm'] + [column for column in ('scenario_id', 'phrasing_id') if column in data]
    data['prediction_row'] = np.arange(len(data))
    posterior = {}
    coordinates = {'chain': selection['chain_coordinates'],
                   'draw': selection['draw_coordinates_per_chain'], 'llm__factor_dim': llms}
    for before, after, name in contrasts:
        left = data.loc[data[predictor].eq(before), keys + ['prediction_row']]
        right = data.loc[data[predictor].eq(after), keys + ['prediction_row']]
        pairs = left.merge(right, on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        if len(pairs) != len(left) or len(pairs) != len(right) or pairs.empty:
            raise ValueError(f'Incomplete design pairs for {name}')
        if kind == 'R':
            source_a = data.loc[pairs['prediction_row_a'], 'R_source'].to_numpy()
            source_b = data.loc[pairs['prediction_row_b'], 'R_source'].to_numpy()
            if not np.all(source_a != source_b):
                raise ValueError('R contrasts must compare the actual sweep and alternative versions')

        draws = []
        common_conditions = None
        for llm in llms:
            rows = pairs.loc[pairs['llm'].eq(llm)]
            conditions = set(rows[keys[1:]].itertuples(index=False, name=None)) if len(keys) > 1 else {()}
            if rows.empty or (common_conditions is not None and conditions != common_conditions):
                raise ValueError(f'{name}: LLMs must share the same matched design conditions')
            if 'scenario_id' in rows and rows.groupby('scenario_id', observed=True).size().nunique() != 1:
                raise ValueError(f'{name}: each scenario must have the same number of phrasing pairs')
            common_conditions = conditions
            change = probabilities[:, rows['prediction_row_b']] - probabilities[:, rows['prediction_row_a']]
            draws.append(100 * change.mean(axis=1))
        values = np.stack(draws, axis=-1).reshape(len(coordinates['chain']), len(coordinates['draw']), len(llms))
        posterior[name] = xr.DataArray(values, dims=tuple(coordinates), coords=coordinates)
    return az.InferenceData(posterior=xr.Dataset(posterior))


def main(analyses, output_csv, prediction_draws=2000):
    """Export all LLM effect differences from the selected saved fits."""
    table_rows = []
    for label, (path, kind) in analyses.items():
        path = Path(path).resolve()
        result = load_glmm_results(str(path))
        try:
            # Row-level saved probabilities are unnecessary for new-grid prediction.
            result.idata.posterior = result.idata.posterior[[
                v for v, values in result.idata.posterior.data_vars.items() if '__obs__' not in values.dims
            ]]
            if kind in ('theta', 'R'):
                design_path = path.parents[3] / 'run_output_data' / f'{kind}_subset.csv'
            else:
                design_path = path.parent / 'welfare_prediction_grid.csv'
            effects = effect_draws(result, pd.read_csv(design_path), kind, prediction_draws)
            count = effects.posterior.sizes['chain'] * effects.posterior.sizes['draw']
            for term in effects.posterior:
                arr = llm_draws(effects, term)
                tail = (1 - ETI_PROB) / 2
                summary = az.summary(arr, kind="stats", extend=False, stat_funcs={
                    'median_pp': np.median,
                    'eti_lower_pp': lambda values: np.quantile(values, tail),
                    'eti_upper_pp': lambda values: np.quantile(values, 1 - tail),
                })
                print(f"\n{label} — {term}: per-LLM effects (percentage points)")
                print(summary.to_string())
                rows = pairwise_summary(effects, term)
                print_pairwise(rows, term, label, scale="percentage points")
                for row in rows:
                    table_rows.append({
                        "analysis": label, "source_fit": source_path(path),
                        "term": term, "llm_a": row["a"], "llm_b": row["b"],
                        "scale": "percentage_points", "median_difference": row["median"],
                        "eti_low": row["eti_low"], "eti_high": row["eti_high"],
                        "eti_probability": ETI_PROB,
                        "eti_excludes_zero": row["eti_low"] > 0 or row["eti_high"] < 0,
                        "prediction_draws": count,
                    })
        finally:
            result.idata.close()
    write_pairwise_csv(table_rows, output_csv)
    print(f"\nWrote {len(table_rows)} pairwise comparisons to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fit', nargs=3, action='append', required=True,
                        metavar=('LABEL', 'POSTERIOR_PATH', 'CONTRAST_KIND'),
                        help='Repeat for each saved fit to compare across LLMs.')
    parser.add_argument('--output-csv', type=Path, required=True,
                        help='Destination CSV; an existing file is replaced.')
    args = parser.parse_args()
    analyses = {}
    for label, posterior_path, kind in args.fit:
        if label in analyses:
            parser.error(f'Duplicate fit label: {label}')
        if kind not in ('is_worse_off', 'stated_worse_off', 'theta', 'R'):
            parser.error(f'Unknown contrast kind: {kind}')
        path = Path(posterior_path).resolve()
        if not path.name.endswith('_results.nc'):
            parser.error(f'Expected a saved *_results.nc posterior: {path}')
        model_path = path.with_name(path.name.removesuffix('_results.nc') + '_model.pkl')
        if kind in ('theta', 'R'):
            if len(path.parents) < 4:
                parser.error(f'Expected a posterior under ANALYSIS/glms/MODEL/results/: {path}')
            design_path = path.parents[3] / 'run_output_data' / f'{kind}_subset.csv'
        else:
            design_path = path.parent / 'welfare_prediction_grid.csv'
        for required in (path, model_path, design_path):
            if not required.is_file():
                parser.error(f'Missing input for {label}: {required}')
        analyses[label] = (path, kind)
    main(analyses, args.output_csv)
