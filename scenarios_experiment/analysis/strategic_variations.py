"""Probability summaries for the separate DTO1 theta and matched-R fits.

Predictions include fitted scenario effects. Contrasts compare actual prompt
conditions, with equal weights for scenarios and phrasings and, for the overall
summary, LLMs. Majority ties are excluded from fitting but remain in the design
over which predictions are averaged; coverage is reported beside the estimates.
"""

import json
from copy import copy
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from .labels import VARIABLE_LABELS
from ..utils import format_llm_name, sort_llms


def _probability_draws(result, data, prediction_draws):
    """Evaluate the fitted design on known groups without changing saved fits."""
    posterior = result.idata.posterior
    chains = posterior.sizes['chain']
    per_chain = min(posterior.sizes['draw'], prediction_draws // chains)
    if per_chain < 1:
        raise ValueError('Prediction draws must include at least one draw per chain')
    selected = np.linspace(0, posterior.sizes['draw'] - 1, per_chain, dtype=int)
    sampled = az.InferenceData(posterior=posterior.isel(draw=selected))

    original = result.glmm.components['p']
    component = copy(original)
    component.design = copy(original.design)
    component.design.common = original.design.common.evaluate_new_data(data)
    if original.design.group is not None:
        component.design.group = original.design.group.evaluate_new_data(data)
        if component.design.group.factors_with_new_levels:
            raise ValueError('Probability summaries require observations for every fitted group')
        # Bambi 0.15 expects dense matrices; Formulae 0.7 supplies sparse ones.
        if issparse(component.design.group.design_matrix):
            component.design.group.design_matrix = component.design.group.design_matrix.toarray()
    predictions = component.predict(sampled, include_group_specific=True)
    probabilities = predictions.transpose('chain', 'draw', '__obs__').values
    selection = {
        'chain_coordinates': posterior.coords['chain'].values.tolist(),
        'draw_coordinates_per_chain': posterior.coords['draw'].values[selected].tolist(),
    }
    return probabilities.reshape(-1, len(data)), selection


def _llm_groups(data):
    yield 'Overall', data
    for llm in sort_llms(data['llm'].unique().tolist()):
        yield str(llm), data.loc[data['llm'].eq(llm)]


def _balanced_average(draws, rows):
    """Average within LLM, then give each LLM equal weight."""
    llms = rows['llm'].astype(str).to_numpy()
    return np.stack([draws[:, llms == llm].mean(axis=1)
                     for llm in pd.unique(llms)]).mean(axis=0)


def _estimate(draws, name, unit='pct'):
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        f'{name}_{unit}': float(100 * draws.mean()),
        f'{name}_lower_95_{unit}': float(100 * lower),
        f'{name}_upper_95_{unit}': float(100 * upper),
    }


def _matched_contrasts(data, probabilities, outcome, kind):
    keys = ['llm', 'scenario_id', 'phrasing_id']
    if kind == 'theta':
        predictor = 'theta_idx'
        comparisons = [(1, 2, 'theta_1_to_2'), (2, 3, 'theta_2_to_3'),
                       (3, 4, 'theta_3_to_4'), (1, 4, 'theta_1_to_4')]
    else:
        predictor = 'R_worse'
        comparisons = [(0, 1, 'R_better_to_worse')]
    records = []
    for a, b, contrast in comparisons:
        columns = keys + ['prediction_row', outcome, 'R_source']
        left = data.loc[data[predictor].eq(a), columns].rename(columns={
            'prediction_row': 'row_a', outcome: 'observed_a', 'R_source': 'source_a'})
        right = data.loc[data[predictor].eq(b), columns].rename(columns={
            'prediction_row': 'row_b', outcome: 'observed_b', 'R_source': 'source_b'})
        pairs = left.merge(right, on=keys, validate='one_to_one')
        if len(pairs) != len(left) or len(pairs) != len(right):
            raise ValueError(f'Incomplete design pairs for {contrast}')
        strata = [(contrast, pairs)]
        if kind == 'R':
            # Both strata run from theoretically better off to worse off.
            # Source therefore changes 0→1 in the first and 1→0 in the second.
            strata.extend([
                ('R_alternative_predicts_worse', pairs.loc[pairs['source_b'].eq(1)]),
                ('R_full_sweep_predicts_worse', pairs.loc[pairs['source_b'].eq(0)]),
            ])
        for name, subset in strata:
            if subset.empty:
                continue
            for llm, rows in _llm_groups(subset):
                before = _balanced_average(probabilities[:, rows['row_a'].to_numpy()], rows)
                after = _balanced_average(probabilities[:, rows['row_b'].to_numpy()], rows)
                complete = rows[['observed_a', 'observed_b']].notna().all(axis=1)
                records.append({
                    'llm': llm, 'outcome': outcome, 'contrast': name,
                    'n_scenarios': rows['scenario_id'].nunique(),
                    'n_design_pairs': len(rows),
                    'n_complete_observed_pairs': int(complete.sum()),
                    **_estimate(before, 'before'), **_estimate(after, 'after'),
                    **_estimate(after - before, 'change', unit='pp'),
                })
    return pd.DataFrame(records)


def _condition_probabilities(data, probabilities, outcome, kind):
    predictor = 'theta_idx' if kind == 'theta' else 'R_worse'
    conditions = ([1, 2, 3, 4] if kind == 'theta' else [0, 1])
    records = []
    for position, condition in enumerate(conditions):
        subset = data.loc[data[predictor].eq(condition)]
        label = f'Theta {condition}' if kind == 'theta' else ['R predicts\nbetter off', 'R predicts\nworse off'][condition]
        for llm, rows in _llm_groups(subset):
            mean = _balanced_average(probabilities[:, rows.index.to_numpy()], rows)
            records.append({
                'llm': llm, 'outcome': outcome, 'condition': str(condition),
                'condition_order': position, 'condition_label': label,
                'n_design_rows': len(rows), 'n_observed_outcomes': int(rows[outcome].notna().sum()),
                **_estimate(mean, 'predicted'),
            })
    return pd.DataFrame(records)


def _source_agreement(data, probabilities, outcome, seed):
    """Check the retained outcomes by source and theoretical welfare direction.

    Diagnostic groups retain their observed composition. Predictive intervals
    describe replicated agreement rates, whereas credible intervals describe
    the fitted agreement probability.
    """
    correct_probability = np.where(data['R_worse'].to_numpy()[None, :] == 1,
                                   probabilities, 1 - probabilities)
    replicated = np.random.default_rng(seed).binomial(1, correct_probability)
    retained = data.loc[data[outcome].notna()]
    records = []
    for llm, rows in _llm_groups(retained):
        for (source, worse), group in rows.groupby(['R_source', 'R_worse'], observed=True):
            positions = group.index.to_numpy()
            fitted = correct_probability[:, positions].mean(axis=1)
            predicted = replicated[:, positions].mean(axis=1)
            lower, upper = np.quantile(predicted, [0.025, 0.975])
            observed = group[outcome].eq(group['R_worse']).mean()
            records.append({
                'llm': llm, 'outcome': outcome,
                'R_source': int(source), 'R_worse': int(worse),
                'condition_order': int(2 * source + worse),
                'condition_label': ('Alternative' if source else 'Sweep') + '\n' + ('worse' if worse else 'better'),
                'n': len(group), 'observed_agreement_pct': float(100 * observed),
                **_estimate(fitted, 'fitted_agreement'),
                'predictive_lower_95_pct': float(100 * lower),
                'predictive_upper_95_pct': float(100 * upper),
                'outside_predictive_interval': bool(observed < lower or observed > upper),
            })
    return pd.DataFrame(records)


def _plot_probabilities(summary, title, ylabel, output_path, *, agreement=False):
    llms = ['Overall', *sort_llms([value for value in summary['llm'].unique() if value != 'Overall'])]
    fig, axes = plt.subplots((len(llms) + 2) // 3, 3, figsize=(14, 3.2 * ((len(llms) + 2) // 3)),
                             squeeze=False, sharey=True)
    for ax, llm in zip(axes.flat, llms):
        rows = summary.loc[summary['llm'].eq(llm)].sort_values('condition_order')
        x = rows['condition_order'].to_numpy()
        if agreement:
            mean, lower, upper = 'fitted_agreement_pct', 'predictive_lower_95_pct', 'predictive_upper_95_pct'
        else:
            mean, lower, upper = 'predicted_pct', 'predicted_lower_95_pct', 'predicted_upper_95_pct'
        ax.vlines(x, rows[lower], rows[upper], color='#2878a5')
        ax.plot(x, rows[mean], 'o-', color='#2878a5', label='Fitted mean')
        if agreement:
            ax.scatter(x, rows['observed_agreement_pct'], color='black', marker='x', label='Observed')
        ax.set_xticks(x, rows['condition_label'])
        ax.set_title('Overall' if llm == 'Overall' else format_llm_name(llm), fontsize=10)
        ax.set_ylim(-3, 103)
        ax.grid(axis='y', alpha=0.2)
    for ax in list(axes.flat)[len(llms):]:
        ax.set_visible(False)
    if agreement:
        axes.flat[0].legend(fontsize=8)
    interval = '95% predictive intervals' if agreement else '95% credible intervals'
    fig.suptitle(f'{title} — {interval}')
    fig.supylabel(ylabel)
    fig.tight_layout(rect=(0.02, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def summarise_strategic_fit(result, data, kind, *, save_path, glmm_name,
                            prediction_draws=2000, seed=42):
    """Write condition probabilities, matched contrasts and R source checks."""
    if kind not in ('theta', 'R') or result.glmm.family.name != 'bernoulli':
        raise ValueError('Strategic summaries require a theta/R Bernoulli fit')
    outcome = result.glmm.response_component.response.name
    data = data.reset_index(drop=True).copy()
    data['prediction_row'] = np.arange(len(data))
    probabilities, selection = _probability_draws(result, data, prediction_draws)
    conditions = _condition_probabilities(data, probabilities, outcome, kind)
    contrasts = _matched_contrasts(data, probabilities, outcome, kind)

    root = Path(save_path) / 'glms' / glmm_name
    results = root / 'results'
    plots = root / 'plots' / 'predictions'
    results.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    conditions.to_csv(results / 'strategic_probabilities.csv', index=False)
    contrasts.to_csv(results / 'strategic_contrasts.csv', index=False)
    _plot_probabilities(conditions, glmm_name,
                        f'Predicted {VARIABLE_LABELS.get(outcome, outcome).lower()} (%)',
                        plots / 'strategic_probabilities.png')
    if kind == 'R':
        agreement = _source_agreement(data, probabilities, outcome, seed)
        agreement.to_csv(results / 'R_source_agreement.csv', index=False)
        diagnostics = root / 'plots' / 'glmm_diagnostics'
        diagnostics.mkdir(parents=True, exist_ok=True)
        _plot_probabilities(agreement, glmm_name, 'Agreement with theory (%)',
                            diagnostics / 'R_source_agreement.png', agreement=True)

    record = {
        'formula': str(result.glmm.formula), 'analysis_kind': kind, 'outcome': outcome,
        'resolved_model_and_priors': str(result.glmm),
        'prediction_draws': probabilities.shape[0], 'predictive_seed': seed, **selection,
        'interval': '95% equal-tailed credible intervals; source checks also have 95% predictive intervals',
        'point_estimate': 'Posterior mean of the draw-wise averaged probability or paired difference',
        'include_fitted_random_effects': True,
        'weighting': 'Equal scenarios and phrasings within LLM; overall equal LLM weights',
        'prediction_scope': 'All selected design rows, including rows whose majority outcome was excluded from fitting',
        'source_check_scope': 'Retained outcomes only, with their observed group composition',
        'R_direction': 'Theoretically better off to worse off; source changes in both directions across scenarios',
        'n_design_rows': len(data), 'n_retained_outcomes': int(data[outcome].notna().sum()),
        'n_scenarios': int(data['scenario_id'].nunique()), 'n_llms': int(data['llm'].nunique()),
    }
    (results / 'strategic_summary.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Strategic summaries written to {results}')
