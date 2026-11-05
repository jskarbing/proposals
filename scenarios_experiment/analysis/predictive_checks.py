"""Grouped predictive checks for DTO Bernoulli majority-judgement models.

Replications keep the fitted rows, predictors and group effects. These are
in-sample checks of retained majority judgements, not checks of repetitions or
predictions for new scenarios. Intervals describe replicated group proportions.
"""

import json
import math
from pathlib import Path
import textwrap

import arviz as az
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .glmm import predict_in_sample
from ..utils import format_llm_name, sort_llms


GROUPINGS = {
    'llm_condition_phrasing': ['llm', 'condition_value', 'phrasing_id'],
    'scenario_condition': ['scenario_id', 'condition_value'],
}
CONDITION_LABELS = {
    'is_worse_off': 'Observed welfare assessment',
    'stated_worse_off': 'Supplied welfare assessment',
    'theta_idx': 'Theta',
    'R_worse': 'Theoretical welfare under R',
}
OUTCOME_LABELS = {
    'is_threat': 'Threat judgements (%)',
    'is_worse_off': 'Worse-off judgements (%)',
}
PREDICTIVE_COLOUR = '#2878a5'


def _replicate_outcomes(result, n_draws, rng):
    """Select equally from each chain and simulate one outcome per fitted row."""
    if result.glmm.family.name != 'bernoulli':
        raise ValueError('Grouped DTO checks require Bernoulli majority models.')
    posterior = result.idata.posterior
    n_chains = posterior.sizes['chain']
    if n_draws < n_chains or n_draws % n_chains:
        raise ValueError('Prediction draws must be a positive multiple of the chain count.')
    per_chain = min(n_draws // n_chains, posterior.sizes['draw'])
    positions = np.sort(rng.choice(posterior.sizes['draw'], per_chain, replace=False))
    sampled = az.InferenceData(posterior=posterior.isel(draw=positions).copy(deep=True))
    predict_in_sample(result.glmm, sampled, kind='response_params', inplace=True)
    probabilities = sampled.posterior['p'].transpose('chain', 'draw', '__obs__').values
    probabilities = probabilities.reshape(n_chains * per_chain, -1)
    replicated = rng.binomial(1, probabilities).astype(np.uint8)
    selection = {
        'prediction_draws': n_chains * per_chain,
        'chain_coordinates': posterior.coords['chain'].values.tolist(),
        'draw_coordinates_per_chain': posterior.coords['draw'].values[positions].tolist(),
    }
    return probabilities, replicated, selection


def _summarise_groups(rows, outcome, probabilities, replicated):
    observed = rows[outcome].to_numpy(dtype=int)
    summaries = []
    for view, columns in GROUPINGS.items():
        for key, positions in rows.groupby(columns, observed=True, sort=True).indices.items():
            rates = replicated[:, positions].mean(axis=1)
            lower, median, upper = np.quantile(rates, [.025, .5, .975])
            observed_rate = float(observed[positions].mean())
            summaries.append({
                'view': view,
                **dict(zip(columns, key)),
                'n': len(positions),
                'observed_positives': int(observed[positions].sum()),
                'observed_rate': observed_rate,
                'fitted_mean_rate': float(probabilities[:, positions].mean()),
                'predictive_median': float(median),
                'predictive_lower_95': float(lower),
                'predictive_upper_95': float(upper),
                'outside_predictive_95': bool(observed_rate < lower or observed_rate > upper),
            })
    return pd.DataFrame(summaries)


def _plot_groups(summary, view, condition, outcome, title, output_path):
    table = summary.loc[summary['view'] == view]
    by_llm = view == 'llm_condition_phrasing'
    panel_column = 'llm' if by_llm else 'scenario_id'
    panels = table[panel_column].unique().tolist()
    panels = sort_llms(panels) if by_llm else sorted(panels)
    levels = [1, 2, 3, 4] if condition == 'theta_idx' else [0, 1]
    combinations = ([(value, phrasing) for value in levels for phrasing in ('positive', 'negative')]
                    if by_llm else [(value, None) for value in levels])
    n_columns = min(5, len(panels))
    n_rows = math.ceil(len(panels) / n_columns)
    height = 3.1 * n_rows + 1.3
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(18, height), sharey=True, squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        panel_data = table.loc[table[panel_column] == panel]
        labels = []
        for x, (value, phrasing) in enumerate(combinations):
            match = panel_data.loc[panel_data['condition_value'] == value]
            if by_llm:
                match = match.loc[match['phrasing_id'] == phrasing]
            name = f'θ{value}' if condition == 'theta_idx' else ('Better' if value == 0 else 'Worse')
            if by_llm:
                name += '\nPos.' if phrasing == 'positive' else '\nNeg.'
            if match.empty:
                labels.append(f'{name}\nn=0')
                continue
            row = match.iloc[0]
            labels.append(f'{name}\nn={int(row["n"])}')
            median = 100 * row['predictive_median']
            lower = 100 * row['predictive_lower_95']
            upper = 100 * row['predictive_upper_95']
            ax.errorbar(x + .06, median, yerr=[[median - lower], [upper - median]],
                        fmt='s', color=PREDICTIVE_COLOUR, markerfacecolor='white',
                        markersize=5, capsize=3, linewidth=1.6, zorder=2)
            ax.scatter(x - .06, 100 * row['observed_rate'], color='black', s=24, zorder=3)
        panel_title = format_llm_name(panel) if by_llm else str(panel)
        ax.set_title(textwrap.fill(panel_title, 27), fontsize=10)
        ax.set_xticks(range(len(combinations)), labels, fontsize=7)
        ax.set_xlim(-.45, len(combinations) - .55)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(OUTCOME_LABELS[outcome])
    grouping = 'LLM, condition and phrasing' if by_llm else 'Scenario and condition'
    fig.suptitle(f'{title}: {grouping}', fontsize=14, y=1 - .12 / height)
    handles = [
        Line2D([], [], color='black', marker='o', linestyle='none', label='Observed rate'),
        Line2D([], [], color=PREDICTIVE_COLOUR, marker='s', markerfacecolor='white',
               label='Replicated rate: median and 95% predictive interval'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1 - .42 / height),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .12 / height, f'{CONDITION_LABELS[condition]}. n = retained majority judgements.',
             ha='center', fontsize=10)
    fig.subplots_adjust(top=1 - 1.1 / height, bottom=.85 / height, hspace=.7, wspace=.18)
    fig.savefig(output_path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def grouped_predictive_checks(result, data, *, condition, save_path, glmm_name,
                              prediction_draws=2000, seed=42):
    """Save two grouped plots, their numerical summaries and simulation settings."""
    outcome = result.glmm.response_component.response.name
    retained = result.glmm.components['p'].design.data.index
    rows = data.loc[retained].copy().reset_index(drop=True)
    observed = result.idata.observed_data[outcome].values.reshape(-1)
    if not np.array_equal(rows[outcome].to_numpy(), observed):
        raise ValueError('Grouped checks require metadata in the exact fitted observation order.')
    rows['condition_value'] = rows[condition].astype(int)
    probabilities, replicated, selection = _replicate_outcomes(
        result, prediction_draws, np.random.default_rng(seed))
    if replicated.shape[1] != len(rows):
        raise ValueError('Predictive outcomes and retained metadata have different lengths.')
    summary = _summarise_groups(rows, outcome, probabilities, replicated)
    summary.insert(0, 'model', glmm_name)
    summary.insert(1, 'outcome', outcome)
    summary.insert(2, 'condition', condition)
    root = Path(save_path) / 'glms' / glmm_name
    results_dir = root / 'results'
    plot_dir = root / 'plots/glmm_diagnostics'
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_dir / 'grouped_predictive_checks.csv', index=False)
    metadata = {
        'model': glmm_name, 'outcome': outcome, 'condition': condition,
        'seed': seed, 'retained_rows': len(rows), 'source_row_indices': retained.tolist(),
        'include_fitted_group_effects': True, 'interval': '95% equal-tailed posterior predictive',
        'groupings': GROUPINGS, **selection,
    }
    (results_dir / 'grouped_predictive_checks.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for view in GROUPINGS:
        _plot_groups(summary, view, condition, outcome, glmm_name,
                     plot_dir / f'grouped_{view}.png')
    print(f'Grouped predictive checks saved to {plot_dir}')
    return summary
