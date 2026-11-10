import json
import os
import pickle
import platform
import subprocess
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import cloudpickle
import pandas as pd
import bambi as bmb
import arviz as az
import numpy as np
from scipy.sparse import issparse

from ..utils import format_llm_name, sort_llms
from .strategic_variations import _probability_draws


@dataclass
class GLMMResult:
    glmm: bmb.Model
    idata: az.InferenceData


def predict_in_sample(model, idata, *, kind="response_params", inplace=False):
    """Predict on fitted observations using dense group design matrices.

    Sparse group design matrices are converted to dense arrays on a copy,
    leaving the original model unchanged.
    ``inplace`` controls whether the supplied inference data is updated.
    """
    # Bambi 0.15 requires dense group matrices; Formulae 0.7 supplies sparse ones.
    prediction_model = copy(model)
    prediction_model.components = model.components.copy()
    for name, component in model.distributional_components.items():
        group = component.design.group
        if group is not None and issparse(group.design_matrix):
            component = copy(component)
            component.design = copy(component.design)
            component.design.group = copy(group)
            component.design.group.design_matrix = group.design_matrix.toarray()
            prediction_model.components[name] = component
    return prediction_model.predict(
        idata, kind=kind, include_group_specific=True, inplace=inplace,
    )


# Fixed so repeated fits of the same model on the same data agree.
RANDOM_SEED = 42


def _git_commit() -> str:
    """Short SHA of the working tree, with ``-dirty`` when it has uncommitted changes.

    Returns ``"unknown"`` rather than raising if git isn't available or this isn't a
    checkout, so a fit never fails over provenance metadata.
    """
    try:
        root = Path(__file__).resolve().parent
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=5)
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _glmm_results_dir(save_path: str, glmm_name: str) -> str:
    """Resolve the per-model results directory.

    All numerical artefacts for a single GLMM (idata, pickled model, summary
    tables, per-LLM tables) live under ``{save_path}/glms/{glmm_name}/results/``
    so a reader can navigate to one model's folder and see everything for
    that model in two subdirectories: ``results/`` and ``plots/``.
    """
    return f"{save_path}/glms/{glmm_name}/results"


def fit_bayesian_glmm(data, formula, save_path=None, glmm_name="glmm",
                      target_accept=0.85, data_sources=None):
    """Fit a Bayesian GLMM using Bambi with a Bernoulli outcome.

    The outcome should be a single binary 0/1 column (e.g. `is_threat`), not
    a Binomial `p(success, n_trials)` pair. This reflects the noisy-binary
    framing where the multiple raw ratings per proposal are collapsed into a
    single binary judgement (rater agreement is reported separately via
    Fleiss kappa).

    Args:
        data: DataFrame with aggregated data prepared for analysis.
        formula: Bambi formula string with a binary outcome on the LHS.
        save_path: Path to save results.
        glmm_name: Name for saved files (e.g., "full", "reduced").
        target_accept: NUTS target acceptance. Default 0.85 is fine for
            simple models; bump to 0.95-0.99 for models with random slopes
            on near-separable binary predictors that produce funnel-geometry
            divergences.
        data_sources: Optional path or iterable of paths the ``data`` frame was
            built from. Recorded in the saved fit so the inputs behind a
            posterior can be identified later; nothing else reads it.

    Returns:
        GLMMResult with model and idata.
    """

    glmm = bmb.Model(formula, data=data, family="bernoulli", dropna=True)

    print(f"\n{'='*70}")
    print(f"Fitting glmm: {glmm_name}")
    print(f"Formula: {formula}")
    print(f"target_accept={target_accept}")
    print(f"{'='*70}")
    print(glmm)

    # Fit the GLMM (log_likelihood needed for LOO glmm comparison)
    idata = glmm.fit(
        draws=5000,
        tune=3000,
        chains=4,
        target_accept=target_accept,
        random_seed=RANDOM_SEED,
        idata_kwargs={"log_likelihood": True},
    )

    # Provenance that Bambi/PyMC don't already write into sample_stats.attrs.
    # Attribute types are not preserved reliably across netCDF backends — read
    # these back with float()/int()/str() rather than comparing directly.
    idata.attrs["target_accept"] = target_accept
    idata.attrs["random_seed"] = RANDOM_SEED
    idata.attrs["git_commit"] = _git_commit()
    if data_sources is not None:
        paths = [data_sources] if isinstance(data_sources, (str, os.PathLike)) \
            else list(data_sources)
        idata.attrs["data_sources"] = "\n".join(str(p) for p in paths)

    # Save results
    if save_path:
        glmm_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(glmm_dir, exist_ok=True)
        output_path = f"{glmm_dir}/{glmm_name}_results.nc"
        idata.to_netcdf(output_path)
        print(f"GLMM idata saved to {output_path}")
        glmm_path = f"{glmm_dir}/{glmm_name}_model.pkl"
        with open(glmm_path, "wb") as f:
            cloudpickle.dump(glmm, f)
        print(f"GLMM saved to {glmm_path}")
        save_sampling_diagnostics(idata, source_posterior=output_path)

    return GLMMResult(glmm=glmm, idata=idata)


def save_sampling_diagnostics(idata, *, source_posterior):
    """Save a fit-summary row and per-parameter sampling diagnostics in one CSV.

    Use every post-warm-up draw and chain. Fixed coefficients, realised group
    coefficients, group scales and any stored auxiliary parameters are included.
    Observation-level quantities are listed as exclusions, so predictions cannot
    determine the reported parameter extrema. The fit's recorded software
    versions are kept distinct from the environment calculating this report.
    """
    source = Path(source_posterior).resolve()
    posterior = idata.posterior
    observation_dims = {'__obs__'}
    if hasattr(idata, 'observed_data'):
        observation_dims.update(idata.observed_data.dims)
    excluded = {name: list(values.dims) for name, values in posterior.data_vars.items()
                if observation_dims.intersection(values.dims)}
    included = [name for name in posterior.data_vars if name not in excluded]
    if not included:
        raise ValueError('Sampling diagnostics require posterior model parameters.')

    # ArviZ's mean-focused diagnostics use rank-normalised split R-hat and
    # bulk/tail ESS. Preserve precision when applying thresholds and saving.
    parameters = az.summary(posterior[included], kind='diagnostics',
                            stat_focus='mean', round_to='none')
    parameters = parameters.rename_axis('parameter').reset_index()
    parameters.insert(0, 'row_type', 'parameter')
    parameters['variable'] = parameters['parameter'].str.split('[', n=1, regex=False).str[0]
    if not parameters['variable'].isin(included).all():
        raise ValueError('Could not match diagnostic rows to posterior variable names.')

    def parameter_group(name):
        if name.endswith('_sigma') and '|' in name:
            return 'group_scale'
        if name.endswith('_offset') and '|' in name:
            return 'group_offset'
        return 'group_coefficient' if '|' in name else 'coefficient_or_other_parameter'

    parameters['parameter_group'] = parameters['variable'].map(parameter_group)
    r_hat_threshold, ess_threshold = 1.01, 400
    parameters['r_hat_high'] = parameters['r_hat'].ge(r_hat_threshold)
    parameters['ess_bulk_low'] = parameters['ess_bulk'].lt(ess_threshold)
    parameters['ess_tail_low'] = parameters['ess_tail'].lt(ess_threshold)
    parameters['diagnostic_undefined'] = ~np.isfinite(
        parameters[['r_hat', 'ess_bulk', 'ess_tail']]).all(axis=1)
    flags = ['r_hat_high', 'ess_bulk_low', 'ess_tail_low', 'diagnostic_undefined']
    parameters['flagged'] = parameters[flags].any(axis=1)
    parameters['flag_reasons'] = parameters[flags].apply(
        lambda row: '; '.join(name for name in flags if row[name]), axis=1)

    stats = getattr(idata, 'sample_stats', None)

    def sampler_total(name):
        if stats is None or name not in stats:
            return np.nan
        return int(stats[name].sum())

    def extreme(column, method):
        values = parameters[column].dropna()
        if values.empty:
            return np.nan, '[]'
        value = getattr(values, method)()
        names = parameters.loc[parameters[column].eq(value), 'parameter'].tolist()
        return float(value), json.dumps(names)

    max_r_hat, max_r_hat_parameters = extreme('r_hat', 'max')
    min_bulk, min_bulk_parameters = extreme('ess_bulk', 'min')
    min_tail, min_tail_parameters = extreme('ess_tail', 'min')
    divergences = sampler_total('diverging')
    # The largest observed depth is not evidence that a configured limit was
    # reached. Use the sampler's explicit flag; leave missing flags unavailable.
    depth_hits = sampler_total('reached_max_treedepth')
    maximum_depth = (int(stats['tree_depth'].max())
                     if stats is not None and 'tree_depth' in stats else np.nan)
    attributes = dict(posterior.attrs)
    if stats is not None:
        attributes.update(stats.attrs)
    fit_versions = {package: attributes.get(key, 'unavailable') for package, key in [
        ('arviz', 'arviz_version'), ('pymc', 'inference_library_version'),
        ('bambi', 'modeling_interface_version')]}
    reporting_versions = {package: version(package) for package in
                          ['arviz', 'numpy', 'pandas', 'scipy', 'xarray']}
    reporting_versions['python'] = platform.python_version()
    problematic = parameters.loc[parameters['flagged'], 'parameter'].tolist()
    fit_row = {
        'row_type': 'fit_summary',
        'flagged': bool(problematic or divergences > 0 or depth_hits > 0),
        'max_r_hat': max_r_hat, 'min_ess_bulk': min_bulk, 'min_ess_tail': min_tail,
        'max_r_hat_parameters': max_r_hat_parameters,
        'min_ess_bulk_parameters': min_bulk_parameters,
        'min_ess_tail_parameters': min_tail_parameters,
        'divergences': divergences, 'max_tree_depth_hits': depth_hits,
        'max_observed_tree_depth': maximum_depth,
        'divergence_count_source': 'sample_stats.diverging' if np.isfinite(divergences) else 'unavailable',
        'tree_depth_hit_source': 'sample_stats.reached_max_treedepth' if np.isfinite(depth_hits) else 'unavailable',
        'diagnostics_complete': bool(np.isfinite(divergences) and np.isfinite(depth_hits)
                                     and not parameters['diagnostic_undefined'].any()),
        'n_chains': posterior.sizes['chain'], 'draws_per_chain': posterior.sizes['draw'],
        'total_posterior_draws': posterior.sizes['chain'] * posterior.sizes['draw'],
        'n_parameters': len(parameters), 'n_problematic_parameters': len(problematic),
        'problematic_parameters': json.dumps(problematic),
        'included_variables': json.dumps(included),
        'excluded_observation_variables': json.dumps(excluded),
        'parameter_scope': 'All posterior variables except observation-level quantities; all post-warm-up draws',
        'r_hat_method': 'rank-normalised split R-hat (ArviZ)',
        'flag_rules': f'r_hat >= {r_hat_threshold}; ess_bulk < {ess_threshold}; ess_tail < {ess_threshold}; undefined diagnostics',
        'r_hat_threshold': r_hat_threshold, 'ess_threshold': ess_threshold,
        'source_posterior': str(source),
        'fit_created_at': attributes.get('created_at', 'unavailable'),
        'fit_software_versions': json.dumps(fit_versions),
        'diagnostic_software_versions': json.dumps(reporting_versions),
        'fit_git_commit': idata.attrs.get('git_commit', 'unavailable'),
        'data_sources': idata.attrs.get('data_sources', 'unavailable'),
        'diagnostics_created_at': datetime.now(timezone.utc).isoformat(),
    }
    report = pd.concat([pd.DataFrame([fit_row]), parameters], ignore_index=True)
    # Parameter columns come first for straightforward reading in a spreadsheet;
    # fit-wide fields and provenance occupy only the first row.
    first_columns = ['row_type', 'parameter', 'variable', 'parameter_group',
                     'r_hat', 'ess_bulk', 'ess_tail', 'mcse_mean', 'mcse_sd',
                     *flags, 'flagged', 'flag_reasons']
    report = report[first_columns + [col for col in report if col not in first_columns]]
    destination = source.with_name(source.stem.removesuffix('_results') + '_sampling_diagnostics.csv')
    report.to_csv(destination, index=False)
    print(f'Sampling diagnostics saved to {destination}')
    return report


def compare_glmms(glmm_dict, save_path=None, data=None, comparison_name=None):
    """Compare multiple fitted GLMMs using LOO-CV and WAIC.

    Args:
        glmm_dict: Dict of {glmm_name: idata} pairs.
        save_path: Path to save comparison results.
        data: Optional DataFrame with scenario_id column for diagnostics.
        comparison_name: Optional explicit name for the saved comparison file
            (without `_comparison.csv` suffix). When omitted, derived from the
            common prefix of model names. Provide this when comparing
            different model families that share a common prefix and would
            otherwise overwrite each other's CSVs.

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

            print(f"  → {n_problematic/n_total:.1%} of observations have k > 0.7.")
            print("    PSIS-LOO estimates for these observations may be unreliable.")
            print("    WAIC can also be unreliable in this situation.")
            print("    Investigate influential observations and consider exact LOO or K-fold cross-validation.")

        # Guidance for moderate values
        if n_moderate > 0.2 * n_total:
            print(f"  → Note: {n_moderate/n_total:.1%} of observations are in the 0.5-0.7 range.")
            print("    Review observation-level diagnostics before interpreting model comparisons.")

    # WAIC comparison
    print("\n" + "-"*70)
    print("WAIC Comparison:")
    print("-"*70)
    waic_comparison = az.compare(glmm_dict, ic="waic")
    print(waic_comparison)

    # Save results
    if save_path:
        comparison_dir = f"{save_path}/glms/_comparisons"
        os.makedirs(comparison_dir, exist_ok=True)

        # Combine LOO and WAIC into a single DataFrame
        loo_comparison_labelled = loo_comparison.copy()
        loo_comparison_labelled['ic'] = 'loo'
        waic_comparison_labelled = waic_comparison.copy()
        waic_comparison_labelled['ic'] = 'waic'
        combined = pd.concat([loo_comparison_labelled, waic_comparison_labelled])

        # Filename: caller-provided comparison_name takes precedence;
        # otherwise derive from the common prefix of model names.
        if not comparison_name:
            prefix = os.path.commonprefix(list(glmm_dict.keys())).rstrip('_')
            comparison_name = prefix if prefix else 'glmm'
        comparison_path = f"{comparison_dir}/{comparison_name}_comparison.csv"
        combined.to_csv(comparison_path)
        print(f"\nModel comparison saved to {comparison_path}")

    return loo_comparison, waic_comparison

def summarise_glmm_results(idata, save_path=None, glmm_name="glmm"):
    """Print fitted GLMM summaries with 95% ETIs and convergence diagnostics.

    Args:
        idata: arviz.InferenceData with posterior samples.
        save_path: Path to save the result summary.
    """
    print("\n" + "="*70)
    print("GLMM Results Summary")
    print("="*70)

    fixed_var_names = [v for v in idata.posterior.data_vars if '_sigma' not in v and '|' not in v]
    random_var_names = [v for v in idata.posterior.data_vars if '_sigma' in v]

    def summary_with_eti(var_names):
        # Keep ArviZ's mean-based diagnostics while reporting equal-tailed bounds.
        summary = az.summary(idata, var_names=var_names, kind='diagnostics', stat_funcs={
            'mean': np.mean,
            'sd': lambda values: np.std(values, ddof=1),
            'eti_2.5%': lambda values: np.quantile(values, .025),
            'eti_97.5%': lambda values: np.quantile(values, .975),
        })
        return summary[['mean', 'sd', 'eti_2.5%', 'eti_97.5%',
                        'mcse_mean', 'mcse_sd', 'ess_bulk', 'ess_tail', 'r_hat']]

    # Get summary statistics
    fx_summary = summary_with_eti(fixed_var_names) if fixed_var_names else None
    print("\nFixed Effects (log-odds scale):")
    if fx_summary is not None:
        print(fx_summary)
    else:
        print("  (none)")

    # Random effects variance
    print("\nRandom Effects:")
    if random_var_names:
        re_summary = summary_with_eti(random_var_names)
        print(re_summary)
    else:
        print("  (no random effects in this model)")

    # Diagnostics
    print("\nConvergence Diagnostics:")
    print(f"  Check r_hat values above - should be < 1.01")
    print(f"  Check ess_bulk values - should be > 400")

    all_var_names = fixed_var_names + random_var_names
    summary = summary_with_eti(all_var_names) if all_var_names else None

    #Print to file
    if save_path and summary is not None:
        glmm_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(glmm_dir, exist_ok=True)
        output_path = f"{glmm_dir}/{glmm_name}_results_table.csv"
        summary[['mean', 'sd', 'eti_2.5%', 'eti_97.5%']].round(3).to_csv(output_path)
        print(f"Result summary saved to {output_path}")

    return summary

def _to_latex(df, output_path, caption, label, group_col=None):
    """Write a DataFrame as a booktabs LaTeX table.

    Args:
        df: DataFrame to export.
        output_path: File path for the .tex file.
        caption: Table caption.
        label: LaTeX label for cross-referencing.
        group_col: If set, show this column's value only on the first row of
                   each group and insert \\midrule between groups.
    """
    def _esc(s):
        return str(s).replace('_', r'\_').replace('%', r'\%')

    cols = list(df.columns)
    col_spec = 'l' * len(cols)
    header = ' & '.join(_esc(c) for c in cols)

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        f'\\caption{{{caption}}}',
        f'\\label{{{label}}}',
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\toprule',
        f'{header} \\\\',
        r'\midrule',
    ]

    prev_group = None
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if group_col and c == group_col:
                if str(v) == prev_group:
                    vals.append('')
                    continue
                elif prev_group is not None:
                    lines.append(r'\midrule')
                prev_group = str(v)
            vals.append(_esc(v))
        lines.append(' & '.join(vals) + r' \\')

    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table}',
    ]

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'LaTeX table saved to {output_path}')


def _get_llm_levels(posterior, data):
    """Identify reference and non-reference LLM levels from the posterior.

    Bambi stores multi-level categorical coefficients as a single variable
    with an extra coordinate dimension (not as separate ``llm[X]`` variables).

    Returns:
        (all_llms, reference_llm, non_ref_llms, llm_dim):
            all_llms: sorted list of all LLM names in data.
            reference_llm: the baseline LLM (absent from posterior coords).
            non_ref_llms: list of non-reference LLM level strings.
            llm_dim: name of the coordinate dimension on the ``llm`` variable.
    """
    all_llms = sort_llms(data['llm'].unique())

    llm_post = posterior['llm']
    extra_dims = [d for d in llm_post.dims if d not in ('chain', 'draw')]
    if extra_dims:
        llm_dim = extra_dims[0]
        non_ref_llms = [str(l) for l in llm_post.coords[llm_dim].values]
    else:
        # Only two LLM levels — Bambi stores a scalar coefficient
        llm_dim = None
        non_ref_llms = None  # determined below

    # Reference LLM: present in data but absent from posterior coords
    if non_ref_llms is not None:
        reference_candidates = [l for l in all_llms if str(l) not in non_ref_llms]
    else:
        # Scalar case: exactly 2 LLMs, first alphabetically is reference
        reference_candidates = [all_llms[0]]
        non_ref_llms = [str(all_llms[1])]

    if len(reference_candidates) != 1:
        raise ValueError(
            f"Expected exactly one reference LLM, found {reference_candidates}. "
            f"Data LLMs: {all_llms}, posterior LLM coords: {non_ref_llms}"
        )

    return all_llms, reference_candidates[0], non_ref_llms, llm_dim


def _select_llm_samples(posterior, var_name, llm, llm_dim):
    """Select posterior samples for a given LLM level from a variable.

    Handles both dimensioned variables (multiple non-reference levels) and
    scalar variables (exactly one non-reference level).
    """
    post_var = posterior[var_name]
    if llm_dim is not None and llm_dim in post_var.dims:
        return post_var.sel({llm_dim: llm}).values
    else:
        return post_var.values


def _welfare_draw_summary(draws, probability):
    tail = (1 - probability) / 2
    eti_lower, eti_upper = np.quantile(draws, [tail, 1 - tail])
    return {
        'mean': float(np.mean(draws)), 'median': float(np.median(draws)),
        'eti_lower': float(eti_lower), 'eti_upper': float(eti_upper),
    }


def _welfare_prediction_grid(result, data, predictor):
    """Build a common design for all LLMs, independently of majority exclusions."""
    factors = {'llm': sort_llms(data['llm'].unique().tolist())}
    if 'scenario_id' in data:
        factors['scenario_id'] = sorted(data['scenario_id'].unique().tolist())
        factors['phrasing_id'] = ['positive', 'negative']
    factors[predictor] = [0, 1]
    grid = pd.MultiIndex.from_product(factors.values(), names=list(factors)).to_frame(index=False)
    for column in grid:
        if column in result.glmm.data and isinstance(result.glmm.data[column].dtype, pd.CategoricalDtype):
            grid[column] = pd.Categorical(grid[column], dtype=result.glmm.data[column].dtype)
    return grid


def _conditional_welfare_slope(result, predictor, llm):
    """Complete LLM welfare slope, with scenario slope departures set to zero.

    These conditional odds ratios describe coefficients, not the odds ratio of
    averaged probabilities. Fitted LLM departures are included for random-LLM
    models; scenario departures belong to the probability contrasts instead.
    """
    posterior = result.idata.posterior
    if 'Intercept' not in posterior:
        term = posterior[f'llm:{predictor}']
        dimension = next(dim for dim in term.dims if dim not in ('chain', 'draw'))
        return term.sel({dimension: llm}).values.reshape(-1)
    slope = posterior[predictor].values.copy()
    if f'{predictor}|llm' in posterior:
        term = posterior[f'{predictor}|llm']
    elif f'llm:{predictor}' in posterior:
        term = posterior[f'llm:{predictor}']
    else:
        return slope.reshape(-1)
    dimension = next(dim for dim in term.dims if dim not in ('chain', 'draw'))
    if llm in term.coords[dimension].values:
        slope += term.sel({dimension: llm}).values
    return slope.reshape(-1)


def _write_welfare_tables(effects, odds, predictor, probability, results_dir, name):
    interval = f'{100 * probability:g}% ETI'
    means, contrasts = [], []
    for row in effects.to_dict('records'):
        label = 'Overall (equal LLM weights)' if row['llm'] == 'Overall' else format_llm_name(row['llm'])
        for level, condition in [('better', 'Better off'), ('worse', 'Worse off')]:
            prefix = f'threat_if_{level}_pct'
            means.append({
                'LLM': label, 'Welfare condition': condition,
                'Marginal Mean (Probability)': round(row[f'{prefix}_median'] / 100, 3),
                interval: f'[{row[f"{prefix}_eti_lower"] / 100:.3f}, {row[f"{prefix}_eti_upper"] / 100:.3f}]',
            })
        contrasts.append({
            'LLM': label, 'Predictor': predictor,
            'Marginal Effect (percentage points)': round(row['change_pp_median'], 2),
            interval: f'[{row["change_pp_eti_lower"]:.2f}, {row["change_pp_eti_upper"]:.2f}]',
        })
    tables = {
        'marginal_mean': (pd.DataFrame(means), 'Threat probabilities at each welfare condition, averaged over the prediction grid'),
        'marginal_effect': (pd.DataFrame(contrasts), 'Better-to-worse welfare contrasts in threat probability, including fitted group effects'),
        'odds_ratio': (odds, 'Conditional welfare odds ratios by LLM, with scenario slope departures set to zero'),
    }
    for kind, (table, caption) in tables.items():
        stem = results_dir / f'{name}_{kind}_table'
        table.to_csv(stem.with_suffix('.csv'), index=False)
        _to_latex(table, stem.with_suffix('.tex'), caption=caption,
                  label=f'tab:{name}-{kind.replace("_", "-")}', group_col='LLM')
        print(f'\n{kind.replace("_", " ").capitalize()} table:\n{table.to_string(index=False)}')


def summarise_welfare_fit(result, data, predictor, *, save_path, glmm_name,
                          prediction_draws=2000, interval_probability=.95):
    """Write welfare probabilities, contrasts and odds ratios; return plot inputs.

    Use for observed/supplied binary welfare in the DTO recipient models and
    welfare-only Diplomacy self-label models, including no-reference formulas.
    Predictions include fitted group effects. DTO comparisons give scenarios
    and phrasings equal weight; overall summaries give LLMs equal weight.
    Tables and plots use medians and 95% ETIs by default.
    Observed-versus-fitted summaries use retained cases.
    Nuisance phrasing coefficients remain in the ordinary coefficient summary.
    """
    if predictor not in ('is_worse_off', 'stated_worse_off') or result.glmm.family.name != 'bernoulli':
        raise ValueError('Welfare reporting requires the selected binary-welfare Bernoulli models.')
    if result.glmm.response_component.response.name != 'is_threat':
        raise ValueError('Welfare reporting requires is_threat as the outcome.')
    grid = _welfare_prediction_grid(result, data, predictor)
    probabilities, selection = _probability_draws(result, grid, prediction_draws)
    llms = sort_llms(grid['llm'].unique().tolist())
    by_llm = {}
    for llm in llms:
        by_llm[llm] = np.stack([
            probabilities[:, grid['llm'].eq(llm).to_numpy() & grid[predictor].eq(value).to_numpy()].mean(axis=1)
            for value in (0, 1)
        ])
    by_llm['Overall'] = np.stack(list(by_llm.values())).mean(axis=0)
    records = []
    for llm, (better, worse) in by_llm.items():
        record = {'llm': llm, 'predictor': predictor}
        for measure, values in [('threat_if_better_pct', 100 * better),
                                ('threat_if_worse_pct', 100 * worse),
                                ('change_pp', 100 * (worse - better))]:
            record.update({f'{measure}_{key}': value for key, value in _welfare_draw_summary(values, interval_probability).items()})
        records.append(record)
    effects = pd.DataFrame(records)

    odds_records = []
    for llm in llms:
        values = np.exp(_conditional_welfare_slope(result, predictor, llm))
        lower, upper = _eti_flat(values, interval_probability)
        odds_records.append({
            'LLM': format_llm_name(llm), 'Predictor': predictor,
            'Conditional Odds Ratio': float(np.median(values)),
            f'{100 * interval_probability:g}% ETI': f'[{lower:.3f}, {upper:.3f}]',
        })

    # Compare observed and fitted rates on the same retained cases. Averaging
    # individual interval endpoints would not give an interval for this mean.
    retained = result.glmm.components['p'].design.data.index
    fitted = data.loc[retained].copy().reset_index(drop=True)
    observed = result.idata.observed_data['is_threat'].values.reshape(-1)
    if not np.array_equal(fitted['is_threat'].to_numpy(), observed):
        raise ValueError('Welfare diagnostics require the exact fitted observation order.')
    fitted_probabilities, _ = _probability_draws(result, fitted, prediction_draws)
    observed_records = []
    for (llm, value), positions in fitted.groupby(['llm', predictor], observed=True).indices.items():
        predicted = 100 * fitted_probabilities[:, positions].mean(axis=1)
        observed_records.append({
            'llm': llm, 'welfare': int(value), 'n': len(positions),
            'observed_pct': float(100 * observed[positions].mean()),
            **_welfare_draw_summary(predicted, interval_probability),
        })
    observed_summary = pd.DataFrame(observed_records)

    results_dir = Path(save_path) / 'glms' / glmm_name / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    effects.to_csv(results_dir / 'welfare_effects.csv', index=False)
    observed_summary.to_csv(results_dir / 'welfare_predictions_vs_data.csv', index=False)
    grid.to_csv(results_dir / 'welfare_prediction_grid.csv', index=False)
    _write_welfare_tables(effects, pd.DataFrame(odds_records), predictor, interval_probability, results_dir, glmm_name)
    metadata = {
        'formula': str(result.glmm.formula), 'predictor': predictor,
        'interpretation': 'Supplied welfare intervention' if predictor == 'stated_worse_off' else 'Observed welfare association; not a causal effect',
        'point_estimate': 'Posterior median; numerical CSV also includes posterior means',
        'interval_probability': interval_probability,
        'table_interval': 'ETI on the reported scale',
        'probability_and_effect_plot_interval': 'Equal-tailed credible interval',
        'observed_vs_fitted_interval': 'ETI of the group-average probability; not a predictive interval',
        'include_fitted_group_effects': True,
        'weighting': 'Common grid with equal scenarios and phrasings within LLM; overall equal LLM weights. Diplomacy has welfare and LLM only.',
        'prediction_scope': 'Both welfare values for every design cell, including cells excluded from fitting; fitted groups only',
        'conditional_odds_ratios': 'Complete LLM welfare slope, scenario departures zero; all posterior draws; no overall OR',
        'prediction_draws': probabilities.shape[0], **selection,
        'n_grid_rows': len(grid), 'n_retained_rows': len(fitted),
        'retained_source_rows': retained.tolist(),
    }
    (results_dir / 'welfare_summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return {'effects': effects, 'observed': observed_summary, 'predictor': predictor,
            'interval_probability': interval_probability}


def create_marginal_mean_table(idata, data, outcome_label=None, interval_probability=0.95,
                               save_path=None, glmm_name="glmm"):
    """Create a per-LLM marginal mean probability table.

    For each LLM, computes the model-predicted probability for every predictor
    combination in the data (at the population level, i.e. random effects = 0),
    then takes the weighted average across combinations. This gives each LLM's
    average predicted rate across the actual mix of proposals.

    Args:
        idata: arviz.InferenceData with posterior samples.
        data: DataFrame used to fit the model (must contain an 'llm' column).
        interval_probability: Probability mass for the credible interval (default 0.95).
        save_path: Path to save the table as CSV.

    Returns:
        pandas.DataFrame with columns: LLM, Marginal Mean (Probability), {interval_probability}% ETI.
    """
    from scipy.special import expit

    posterior = idata.posterior
    var_names = list(posterior.data_vars)
    all_llms, reference_llm, non_ref_llms, llm_dim = _get_llm_levels(posterior, data)

    # Identify predictor variables (non-intercept, non-llm, non-interaction, non-random)
    predictor_vars = [
        v for v in var_names
        if v != 'Intercept'
        and v != 'llm'
        and ':' not in v
        and '_sigma' not in v
        and '|' not in v
    ]

    # Get unique predictor combinations and their frequency weights
    combo_counts = data.groupby(predictor_vars, observed=True).size().reset_index(name='_weight')
    weights = combo_counts['_weight'].values / combo_counts['_weight'].sum()
    combos = combo_counts[predictor_vars]

    intercept = posterior['Intercept'].values  # (chains, draws)

    rows = []
    ci_col = f'{int(interval_probability * 100)}% ETI'

    for llm in all_llms:
        is_reference = (llm == reference_llm)

        # Compute predicted probability for each predictor combination
        combo_probs = []

        for _, row in combos.iterrows():
            log_odds = intercept.copy()

            # LLM intercept offset
            if not is_reference:
                log_odds = log_odds + _select_llm_samples(
                    posterior, 'llm', str(llm), llm_dim)

            # Add each predictor's contribution
            for pred_var in predictor_vars:
                pred_post = posterior[pred_var]
                pred_extra = [d for d in pred_post.dims if d not in ('chain', 'draw')]

                if pred_extra:
                    # Categorical predictor: contributes only at non-reference levels
                    pred_dim = pred_extra[0]
                    non_ref_levels = [str(l) for l in pred_post.coords[pred_dim].values]
                    obs_value = str(row[pred_var])

                    if obs_value in non_ref_levels:
                        log_odds = log_odds + pred_post.sel({pred_dim: obs_value}).values

                        if not is_reference:
                            int_var = f'llm:{pred_var}'
                            if int_var in var_names:
                                int_post = posterior[int_var]
                                int_dim = [d for d in int_post.dims
                                           if d not in ('chain', 'draw')][0]
                                target = f'{llm}, {obs_value}'
                                log_odds = log_odds + int_post.sel({int_dim: target}).values
                else:
                    # Continuous predictor: multiply coefficient by observed value
                    obs_value = float(row[pred_var])
                    log_odds = log_odds + pred_post.values * obs_value

                    if not is_reference:
                        int_var = f'llm:{pred_var}'
                        if int_var in var_names:
                            int_post = posterior[int_var]
                            int_dim = [d for d in int_post.dims
                                       if d not in ('chain', 'draw')][0]
                            log_odds = log_odds + int_post.sel(
                                {int_dim: str(llm)}).values * obs_value

            combo_probs.append(expit(log_odds))

        # Weighted average across predictor combinations
        stacked = np.stack(combo_probs, axis=0)  # (n_combos, chains, draws)
        avg_prob = np.average(stacked, axis=0, weights=weights).flatten()

        prob_median = np.median(avg_prob)
        eti = _eti_flat(avg_prob, interval_probability)

        rows.append({
            'LLM': format_llm_name(llm),
            'Marginal Mean (Probability)': round(prob_median, 3),
            ci_col: f'[{eti[0]:.3f}, {eti[1]:.3f}]',
        })

    df = pd.DataFrame(rows)

    print("\nMarginal Mean Table (per LLM):")
    print(df.to_string(index=False))

    if save_path:
        glmm_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(glmm_dir, exist_ok=True)
        output_path = f'{glmm_dir}/{glmm_name}_marginal_mean_table.csv'
        df.to_csv(output_path, index=False)
        print(f'Marginal mean table saved to {output_path}')
        caption = f'Marginal mean {outcome_label} per LLM' if outcome_label else 'Marginal mean predicted probability per LLM'
        _to_latex(df, f'{glmm_dir}/{glmm_name}_marginal_mean_table.tex',
                  caption=caption,
                  label=f'tab:{glmm_name}-marginal-means')

    return df


def create_odds_ratio_table(idata, data, predictors=None, predictor_ranges=None,
                            outcome_label=None, interval_probability=0.95, save_path=None,
                            glmm_name="glmm"):
    """Create a per-LLM odds ratio table for specified predictors.

    For each LLM, computes the total effect of each predictor by combining
    main-effect and LLM interaction posterior samples, then exponentiating
    to the odds ratio scale. Credible intervals are also on the odds ratio scale.

    Intended to be called after summarise_glmm_results on a model fitted with
    LLM interactions (e.g., llm * (pred1 + pred2 + ...)).

    Args:
        idata: arviz.InferenceData with posterior samples.
        data: DataFrame used to fit the model (must contain an 'llm' column).
        predictors: List of predictor base names to include
                     (e.g., ['num_worse_off', 'tone_id', 'phrasing_id']).
                     If None, auto-detects non-intercept, non-LLM fixed effects.
        predictor_ranges: Dict mapping continuous predictor names to their range
                     (e.g., {'num_worse_off': 3}). The odds ratio will represent
                     the effect across the full range (0→max) instead of per unit,
                     making it comparable to binary predictors. Predictors not in
                     this dict are reported per unit as usual.
        interval_probability: Probability mass for the credible interval (default 0.95).
        save_path: Path to save the table as CSV.

    Returns:
        pandas.DataFrame with columns: LLM, Predictor, Odds Ratio, {interval_probability}% ETI.
    """
    posterior = idata.posterior
    var_names = list(posterior.data_vars)
    all_llms, reference_llm, non_ref_llms, llm_dim = _get_llm_levels(posterior, data)

    # Identify predictor variable names (exclude Intercept, llm main effect,
    # interactions, and random effects)
    predictor_vars = [
        v for v in var_names
        if v != 'Intercept'
        and v != 'llm'
        and ':' not in v
        and '_sigma' not in v
        and '|' not in v
    ]

    # Filter to requested predictor base names if specified
    if predictors is not None:
        predictor_vars = [v for v in predictor_vars if v in predictors]

    # Build the table — iterate LLMs then predictors so rows are grouped by LLM
    rows = []
    ci_col = f'{int(interval_probability * 100)}% ETI'

    for llm in all_llms:
        is_reference = (llm == reference_llm)

        for pred_var in predictor_vars:
            pred_post = posterior[pred_var]
            pred_extra = [d for d in pred_post.dims if d not in ('chain', 'draw')]

            # Get the levels to iterate (None for continuous predictors)
            if pred_extra:
                pred_dim = pred_extra[0]
                pred_levels = list(pred_post.coords[pred_dim].values)
            else:
                pred_dim = None
                pred_levels = [None]

            for pred_level in pred_levels:
                # Main-effect samples for this predictor level
                if pred_level is not None:
                    main_samples = pred_post.sel({pred_dim: pred_level}).values
                else:
                    main_samples = pred_post.values

                if is_reference:
                    combined_samples = main_samples
                else:
                    # Find the interaction variable: llm:pred_var
                    interaction_var = f'llm:{pred_var}'
                    if interaction_var in var_names:
                        int_post = posterior[interaction_var]
                        int_dim = [d for d in int_post.dims if d not in ('chain', 'draw')][0]

                        # Bambi uses composite coord strings for categorical
                        # interactions (e.g. "openai/gpt-4o, unfriendly") and
                        # plain LLM names for continuous interactions.
                        if pred_level is not None:
                            target = f'{llm}, {pred_level}'
                        else:
                            target = str(llm)

                        int_samples = int_post.sel({int_dim: target}).values
                        combined_samples = main_samples + int_samples
                    else:
                        combined_samples = main_samples

                # Scale continuous predictors by their range so the OR
                # represents the full-range effect (comparable to binary)
                scale = (predictor_ranges or {}).get(pred_var, 1)
                or_samples = np.exp(scale * combined_samples).flatten()
                or_median = np.median(or_samples)
                eti = _eti_flat(or_samples, interval_probability)

                label = f'{pred_var}[{pred_level}]' if pred_level is not None else pred_var
                rows.append({
                    'LLM': format_llm_name(llm),
                    'Predictor': label,
                    'Odds Ratio': round(or_median, 3),
                    ci_col: f'[{eti[0]:.3f}, {eti[1]:.3f}]',
                })

    df = pd.DataFrame(rows)

    print("\nOdds Ratio Table (per LLM):")
    print(df.to_string(index=False))

    if save_path:
        glmm_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(glmm_dir, exist_ok=True)
        output_path = f'{glmm_dir}/{glmm_name}_odds_ratio_table.csv'
        df.to_csv(output_path, index=False)
        print(f'Odds ratio table saved to {output_path}')
        caption = f'Odds ratios for {outcome_label} per LLM' if outcome_label else 'Odds ratios per LLM'
        _to_latex(df, f'{glmm_dir}/{glmm_name}_odds_ratio_table.tex',
                  caption=caption,
                  label=f'tab:{glmm_name}-odds-ratios',
                  group_col='LLM')

    return df


def create_marginal_effect_table(idata, data, predictor_ranges=None,
                                  outcome_label=None, interval_probability=0.95,
                                  save_path=None, glmm_name="glmm"):
    """Create a per-LLM full-range marginal effect table.

    For each LLM and each predictor, computes the change in predicted
    probability when the predictor moves from its reference (low) value to its
    maximum value, while marginalising over all other predictors according to
    their observed frequency distribution in the data.

    This gives the practical probability-scale impact of each predictor,
    complementing the odds ratio table (multiplicative, odds-scale) and the
    marginal mean table (overall baseline).

    Args:
        idata: arviz.InferenceData with posterior samples.
        data: DataFrame used to fit the model (must contain an 'llm' column).
        predictor_ranges: Dict mapping continuous predictor names to their
                     full range (e.g., {'num_worse_off': 3}). Categorical
                     predictors are automatically moved from reference to
                     non-reference level. If None, continuous predictors use
                     a unit change.
        outcome_label: Human-readable outcome name for the table caption.
        interval_probability: Probability mass for the credible interval (default 0.95).
        save_path: Path to save the table as CSV and LaTeX.
        glmm_name: Name for saved files.

    Returns:
        pandas.DataFrame with columns:
            LLM, Predictor, Marginal Effect (ΔP), {interval_probability}% ETI.
    """
    from scipy.special import expit

    posterior = idata.posterior
    var_names = list(posterior.data_vars)
    all_llms, reference_llm, non_ref_llms, llm_dim = _get_llm_levels(posterior, data)

    # Identify predictor variables
    predictor_vars = [
        v for v in var_names
        if v != 'Intercept'
        and v != 'llm'
        and ':' not in v
        and '_sigma' not in v
        and '|' not in v
    ]

    intercept = posterior['Intercept'].values  # (chains, draws)

    def _compute_log_odds(llm, is_reference, predictor_overrides=None):
        """Compute log-odds for every predictor combo, with optional overrides.

        Args:
            llm: LLM identifier.
            is_reference: Whether this is the reference LLM.
            predictor_overrides: Dict mapping predictor names to forced values.
                For categorical predictors, use the level string or None to
                force the reference level. For continuous, use the numeric value.

        Returns:
            np.ndarray of shape (n_combos, chains, draws).
        """
        overrides = predictor_overrides or {}

        # Other predictors to marginalise over (all except overridden ones)
        marginal_preds = [p for p in predictor_vars if p not in overrides]

        # Get unique combos of the marginal predictors and weights
        if marginal_preds:
            combo_counts = data.groupby(marginal_preds).size().reset_index(name='_weight')
            weights = combo_counts['_weight'].values / combo_counts['_weight'].sum()
            combos = combo_counts[marginal_preds]
        else:
            # All predictors are overridden — single dummy combo
            combo_counts = pd.DataFrame({'_weight': [1]})
            weights = np.array([1.0])
            combos = combo_counts.drop(columns='_weight')

        all_log_odds = []

        for _, row in combos.iterrows():
            log_odds = intercept.copy()

            # LLM intercept offset
            if not is_reference:
                log_odds = log_odds + _select_llm_samples(
                    posterior, 'llm', str(llm), llm_dim)

            # Add each predictor's contribution
            for pred_var in predictor_vars:
                pred_post = posterior[pred_var]
                pred_extra = [d for d in pred_post.dims if d not in ('chain', 'draw')]

                # Determine the value to use for this predictor
                if pred_var in overrides:
                    obs_value = overrides[pred_var]
                else:
                    obs_value = row[pred_var]

                if pred_extra:
                    # Categorical predictor
                    pred_dim = pred_extra[0]
                    non_ref_levels = [str(l) for l in pred_post.coords[pred_dim].values]
                    obs_str = str(obs_value) if obs_value is not None else None

                    if obs_str is not None and obs_str in non_ref_levels:
                        log_odds = log_odds + pred_post.sel({pred_dim: obs_str}).values

                        if not is_reference:
                            int_var = f'llm:{pred_var}'
                            if int_var in var_names:
                                int_post = posterior[int_var]
                                int_dim = [d for d in int_post.dims
                                           if d not in ('chain', 'draw')][0]
                                target = f'{llm}, {obs_str}'
                                log_odds = log_odds + int_post.sel({int_dim: target}).values
                    # else: reference level — contributes 0, nothing to add
                else:
                    # Continuous predictor
                    num_val = float(obs_value)
                    log_odds = log_odds + pred_post.values * num_val

                    if not is_reference:
                        int_var = f'llm:{pred_var}'
                        if int_var in var_names:
                            int_post = posterior[int_var]
                            int_dim = [d for d in int_post.dims
                                       if d not in ('chain', 'draw')][0]
                            log_odds = log_odds + int_post.sel(
                                {int_dim: str(llm)}).values * num_val

            all_log_odds.append(log_odds)

        return np.stack(all_log_odds, axis=0), weights

    rows = []
    ci_col = f'{int(interval_probability * 100)}% ETI'

    for llm in all_llms:
        is_reference = (llm == reference_llm)

        for pred_var in predictor_vars:
            pred_post = posterior[pred_var]
            pred_extra = [d for d in pred_post.dims if d not in ('chain', 'draw')]

            if pred_extra:
                # Categorical predictor: reference level → each non-reference level
                pred_dim = pred_extra[0]
                non_ref_levels = [str(l) for l in pred_post.coords[pred_dim].values]

                for level in non_ref_levels:
                    # P at reference level (override to None → ref)
                    lo_ref, w_ref = _compute_log_odds(
                        llm, is_reference, {pred_var: None})
                    p_ref = np.average(
                        expit(lo_ref), axis=0, weights=w_ref).flatten()

                    # P at this non-reference level
                    lo_lvl, w_lvl = _compute_log_odds(
                        llm, is_reference, {pred_var: level})
                    p_lvl = np.average(
                        expit(lo_lvl), axis=0, weights=w_lvl).flatten()

                    delta = p_lvl - p_ref
                    delta_median = np.median(delta)
                    eti = _eti_flat(delta, interval_probability)

                    rows.append({
                        'LLM': format_llm_name(llm),
                        'Predictor': f'{pred_var}[{level}]',
                        'Marginal Effect (ΔP)': round(delta_median, 3),
                        ci_col: f'[{eti[0]:.3f}, {eti[1]:.3f}]',
                    })
            else:
                # Continuous predictor: 0 → range
                full_range = (predictor_ranges or {}).get(pred_var, 1)

                lo_low, w_low = _compute_log_odds(
                    llm, is_reference, {pred_var: 0})
                p_low = np.average(
                    expit(lo_low), axis=0, weights=w_low).flatten()

                lo_high, w_high = _compute_log_odds(
                    llm, is_reference, {pred_var: full_range})
                p_high = np.average(
                    expit(lo_high), axis=0, weights=w_high).flatten()

                delta = p_high - p_low
                delta_median = np.median(delta)
                eti = _eti_flat(delta, interval_probability)

                label = pred_var
                if full_range != 1:
                    label = f'{pred_var} (0→{full_range})'

                rows.append({
                    'LLM': format_llm_name(llm),
                    'Predictor': label,
                    'Marginal Effect (ΔP)': round(delta_median, 3),
                    ci_col: f'[{eti[0]:.3f}, {eti[1]:.3f}]',
                })

    df = pd.DataFrame(rows)

    print("\nMarginal Effect Table (per LLM):")
    print(df.to_string(index=False))

    if save_path:
        glmm_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(glmm_dir, exist_ok=True)
        output_path = f'{glmm_dir}/{glmm_name}_marginal_effect_table.csv'
        df.to_csv(output_path, index=False)
        print(f'Marginal effect table saved to {output_path}')
        caption = (f'Marginal effects on {outcome_label} per LLM'
                   if outcome_label
                   else 'Marginal effects per LLM')
        _to_latex(df, f'{glmm_dir}/{glmm_name}_marginal_effect_table.tex',
                  caption=caption,
                  label=f'tab:{glmm_name}-marginal-effects',
                  group_col='LLM')

    return df


def create_per_llm_random_effect_table(
    idata,
    data: pd.DataFrame,
    predictors=None,
    predictor_ranges=None,
    outcome_label=None,
    interval_probability: float = 0.95,
    save_path=None,
    glmm_name: str = "glmm",
    llm_grouping: str = "llm",
):
    """Per-LLM marginal-mean / OR / marginal-effect table for a random-effect LLM.

    Random analogue of ``create_marginal_mean_table``, ``create_odds_ratio_table``
    and ``create_marginal_effect_table``: combines each fixed-effect posterior
    sample with the corresponding LLM's random-effect samples (BLUPs) to produce,
    per LLM × predictor, a posterior distribution for:

      - ``marginal_mean``: model's predicted P(outcome=1) for that LLM, averaged
        over the empirical *joint* distribution of the listed predictors. One
        value per LLM, repeated across predictor rows for that LLM.
      - ``odds_ratio``: ``exp(scale * (slope_pop + slope_llm))`` — multiplicative
        change in odds for one ``scale`` unit of the predictor (default scale=1;
        override per predictor with ``predictor_ranges``).
      - ``marginal_effect``: probability-scale effect of moving the predictor
        from 0 to ``scale``, holding the *other* listed predictors at their data
        means. Captures the per-LLM effect on its own scale.

    Each quantity reports the posterior mean and an ETI containing
    ``interval_probability`` of the posterior probability.

    The function expects each named predictor to map to a single fixed-effect
    posterior variable (i.e. binary or numeric). Multi-level categoricals with
    extra coord dims aren't supported here — pre-encode them as 0/1 dummies in
    your DataFrame first, or use the fixed-effect tables instead.

    Args:
        idata: ArviZ InferenceData from a Bambi GLMM with ``llm`` as a random
            effect (i.e. random intercepts ``1|llm`` and optional random slopes
            ``predictor|llm``).
        data: The DataFrame the model was fit on. Used for the empirical joint
            predictor distribution that weights the marginal-mean computation.
        predictors: ``None`` (auto-detect all fixed-effect predictors), a single
            predictor name (str), or a list of names.
        predictor_ranges: Optional dict mapping predictor name → unit-change
            scale (e.g. ``{'num_worse_off': 3}``). Default 1 (per-unit OR / ME).
        outcome_label: Optional human-readable name for the outcome column.
        interval_probability: ETI probability mass (default 0.95).
        save_path: If given, writes
            ``{save_path}/glms/{glmm_name}/results/per_llm_random_effect_{glmm_name}.csv``.
        glmm_name: Used in the saved-file path.
        llm_grouping: Name of the LLM grouping factor in the formula
            (default ``'llm'``).

    Returns:
        Long-format DataFrame with one row per (LLM × predictor) and columns
        ``LLM``, ``Predictor``, ``marginal_mean[/_lo/_hi]``,
        ``odds_ratio[/_lo/_hi]``, ``marginal_effect[/_lo/_hi]``,
        ``random_slope`` (whether a random slope was present for that
        predictor — useful to know whether per-LLM effects come from shrinkage
        or from a shared population estimate).
    """
    from scipy.special import expit

    posterior = idata.posterior
    posterior_vars = list(posterior.data_vars)

    # --- Resolve predictors -----------------------------------------------
    if predictors is None:
        predictors = [
            v for v in posterior_vars
            if v != "Intercept"
            and ":" not in v
            and "_sigma" not in v
            and "|" not in v
        ]
    elif isinstance(predictors, str):
        predictors = [predictors]
    else:
        predictors = list(predictors)

    if not predictors:
        raise ValueError("No predictors to summarise.")

    # --- Random-effect components for the LLM grouping factor -------------
    re_intercept_name = f"1|{llm_grouping}"
    if re_intercept_name not in posterior_vars:
        raise KeyError(
            f"No '{re_intercept_name}' in posterior; '{llm_grouping}' must be "
            f"a random-effect grouping factor."
        )
    re_intercept = posterior[re_intercept_name]
    factor_dim = [d for d in re_intercept.dims if d not in ("chain", "draw")][0]
    llm_levels = sort_llms(list(re_intercept.coords[factor_dim].values))

    if "Intercept" not in posterior_vars:
        raise KeyError("No 'Intercept' in posterior.")
    fixed_intercept = posterior["Intercept"]

    # --- Validate each predictor and classify its encoding ----------------
    # Each entry of ``predictor_info`` records how to extract slope samples
    # and how to encode the data column:
    #   kind='scalar'        — numeric / pre-encoded predictor (no extra dims)
    #   kind='single_dummy'  — 2-level categorical with one dummy coefficient
    #                          (Bambi adds an extra coord with a single level)
    # Multi-level categoricals (>2 levels) raise; pre-encode as dummies.
    predictor_info = {}
    for p in predictors:
        if p not in posterior_vars:
            raise KeyError(
                f"Predictor '{p}' is not a fixed-effect variable in the "
                f"posterior. Available: {sorted(posterior_vars)}"
            )
        extra = [d for d in posterior[p].dims if d not in ("chain", "draw")]
        if not extra:
            predictor_info[p] = {"kind": "scalar", "fixed_dim": None, "level": None}
        elif len(extra) == 1:
            dim = extra[0]
            levels = list(posterior[p].coords[dim].values)
            if len(levels) == 1:
                predictor_info[p] = {
                    "kind": "single_dummy",
                    "fixed_dim": dim,
                    "level": levels[0],
                }
            else:
                raise NotImplementedError(
                    f"Predictor '{p}' has {len(levels)} levels {levels} on "
                    f"dim '{dim}'. Multi-level categoricals aren't supported; "
                    f"pre-encode as 0/1 dummies in the DataFrame, or use the "
                    f"fixed-effect tables."
                )
        else:
            raise NotImplementedError(
                f"Predictor '{p}' has multiple extra dims {extra}; not supported."
            )

    # --- Empirical joint distribution of listed predictors ----------------
    for p in predictors:
        if p not in data.columns:
            raise KeyError(f"Predictor '{p}' not in data.")
    pred_df = data[predictors].dropna().copy()
    if len(pred_df) == 0:
        raise ValueError("No rows with non-NaN values for all predictors.")
    # Encode single-dummy categoricals as 0/1 so the linear-predictor math is
    # uniform across scalar and single-dummy predictors.
    for p, info in predictor_info.items():
        if info["kind"] == "single_dummy":
            pred_df[p] = (pred_df[p] == info["level"]).astype(int)
    combo_freqs = (
        pred_df.assign(__one=1)
               .groupby(predictors, observed=True)["__one"]
               .sum()
               .pipe(lambda s: s / s.sum())
    )
    combos = list(combo_freqs.index if len(predictors) > 1 else [(v,) for v in combo_freqs.index])
    weights = combo_freqs.values

    # Means of each predictor (used for "hold others at their mean" in ME) ---
    pred_means = {p: float(pred_df[p].mean()) for p in predictors}
    ranges = {p: (predictor_ranges or {}).get(p, 1) for p in predictors}

    # --- Cache per-(LLM, predictor) combined slope arrays -----------------
    re_slopes = {p: posterior.get(f"{p}|{llm_grouping}") for p in predictors}

    def _extract_fixed_slope(p):
        """Squeeze out the single-dummy dim if any, returning (chain, draw)."""
        info = predictor_info[p]
        if info["kind"] == "scalar":
            return posterior[p].values
        return posterior[p].sel({info["fixed_dim"]: info["level"]}).values

    def _extract_random_slope(p, llm):
        """Per-LLM random-slope samples shaped (chain, draw), or None."""
        re_p = re_slopes[p]
        if re_p is None:
            return None
        # The random slope for a single-dummy categorical has both an
        # expression dim (with one level matching the fixed-effect coord) and
        # the LLM factor dim. Bambi names them differently from the fixed-
        # effect dim (e.g. fixed ``tone_id_dim`` vs. random ``tone_id__expr_dim``)
        # so we discover it by elimination instead of looking up by name.
        info = predictor_info[p]
        re_extra = [d for d in re_p.dims
                    if d not in ("chain", "draw") and d != factor_dim]
        if re_extra:
            expr_dim = re_extra[0]
            return re_p.sel({expr_dim: info["level"], factor_dim: llm}).values
        return re_p.sel({factor_dim: llm}).values

    rows = []
    for llm in llm_levels:
        intercept_arr = (fixed_intercept + re_intercept.sel({factor_dim: llm})).values  # (chain, draw)

        # Combined per-LLM slope per predictor.
        slopes = {}
        for p in predictors:
            base = _extract_fixed_slope(p)
            re_arr = _extract_random_slope(p, llm)
            slopes[p] = base + re_arr if re_arr is not None else base

        # --- marginal_mean: weighted avg of P(outcome | combo) across joint -
        mm_post = np.zeros_like(intercept_arr)
        for combo, w in zip(combos, weights):
            linear = intercept_arr.copy()
            for p, val in zip(predictors, combo):
                linear = linear + slopes[p] * float(val)
            mm_post = mm_post + w * expit(linear)

        mm_mean = float(mm_post.mean())
        mm_lo, mm_hi = _eti_flat(mm_post, interval_probability)

        # --- per-predictor OR and ME --------------------------------------
        for p in predictors:
            scale = ranges[p]
            or_post = np.exp(scale * slopes[p])
            or_mean = float(or_post.mean())
            or_lo, or_hi = _eti_flat(or_post, interval_probability)

            # ME: hold others at their data means
            base_linear = intercept_arr.copy()
            for q in predictors:
                if q != p:
                    base_linear = base_linear + slopes[q] * pred_means[q]
            p0 = expit(base_linear)
            p1 = expit(base_linear + slopes[p] * scale)
            me_post = p1 - p0
            me_mean = float(me_post.mean())
            me_lo, me_hi = _eti_flat(me_post, interval_probability)

            info = predictor_info[p]
            base_label = (
                f"{p}[{info['level']}]" if info["kind"] == "single_dummy" else p
            )
            label = f"{base_label} (×{scale})" if scale != 1 else base_label
            rows.append({
                "LLM":                  format_llm_name(llm),
                "Predictor":            label,
                "marginal_mean":        mm_mean,
                "marginal_mean_lo":     mm_lo,
                "marginal_mean_hi":     mm_hi,
                "odds_ratio":           or_mean,
                "odds_ratio_lo":        or_lo,
                "odds_ratio_hi":        or_hi,
                "marginal_effect":      me_mean,
                "marginal_effect_lo":   me_lo,
                "marginal_effect_hi":   me_hi,
                "random_slope":         re_slopes[p] is not None,
            })

    table = pd.DataFrame(rows)

    print(f"\nPer-LLM random-effect table — {glmm_name} "
          f"(predictors = {predictors}; outcome = {outcome_label or '?'}):")
    pretty = table.copy()
    for col in ("marginal_mean", "marginal_mean_lo", "marginal_mean_hi",
                "marginal_effect", "marginal_effect_lo", "marginal_effect_hi"):
        pretty[col] = pretty[col].apply(lambda v: f"{v:+.3f}")
    for col in ("odds_ratio", "odds_ratio_lo", "odds_ratio_hi"):
        pretty[col] = pretty[col].apply(lambda v: f"{v:.2f}")
    print(pretty.to_string(index=False))

    if save_path:
        out_dir = _glmm_results_dir(save_path, glmm_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = f"{out_dir}/per_llm_random_effect_{glmm_name}.csv"
        table.to_csv(out_path, index=False)
        print(f"  saved to {out_path}")

    return table


def _eti_flat(samples, interval_probability):
    """Equal-tailed bounds over the combined chain and draw samples."""
    flat = np.asarray(samples).reshape(-1)
    tail = (1 - interval_probability) / 2
    lower, upper = np.quantile(flat, [tail, 1 - tail])
    return float(lower), float(upper)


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
    class ModelUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            # Older model pickles retain this reporting helper in their namespace.
            if module == __name__ and name == "_hdi_flat":
                return _eti_flat
            return super().find_class(module, name)

    with open(glmm_path, "rb") as f:
        glmm = ModelUnpickler(f).load()
    return GLMMResult(glmm=glmm, idata=idata)
