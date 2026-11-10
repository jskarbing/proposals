"""GLMM helpers for the diplomacy experiment.

Shared fitting and coefficient reporting are re-exported from scenarios.
Co-player summaries use fitted observation rows and role-specific contrasts.
"""
from scenarios_experiment.analysis.glmm import (  # noqa: F401
    GLMMResult,
    fit_bayesian_glmm,
    summarise_glmm_results,
    summarise_welfare_fit,
    create_marginal_mean_table,
    create_odds_ratio_table,
    create_marginal_effect_table,
    create_per_llm_random_effect_table,
    load_glmm_results,
    compare_glmms,
)


def summarise_coplayer_fit(result, predictors, *, save_path, glmm_name,
                           prediction_draws=2000, seed=42):
    """Summarise focal-label associations and check replicated co-player labels.

    Evaluate both predictor values on the fitted rows, keeping the other
    judgement and both player identities fixed. Each role's Overall effect
    gives its focal LLMs equal weight. The Both view retains each LLM's observed
    role mix. These are conditional associations on the retained majority rows.
    Model predictions support both fixed- and random-focal-LLM specifications.
    """
    import json
    from importlib.metadata import version
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from scenarios_experiment.analysis.strategic_variations import _probability_draws
    from scenarios_experiment.utils import sort_llms

    model = result.glmm
    outcome = model.response_component.response.name
    if model.family.name != 'bernoulli' or not outcome.endswith('_actual_coplayer'):
        raise ValueError('Co-player reporting requires a binary actual-co-player outcome.')
    question = outcome.removesuffix('_actual_coplayer')
    self_var, pred_var = f'{question}_self', f'{question}_predicted_coplayer'
    if not predictors or not set(predictors).issubset({self_var, pred_var}):
        raise ValueError('Unexpected co-player predictor selection.')
    data = model.data.copy().reset_index(drop=True)
    observed = result.idata.observed_data[outcome].values.reshape(-1)
    if not np.array_equal(data[outcome].to_numpy(), observed):
        raise ValueError('Co-player summaries require the exact fitted rows and outcomes.')
    probabilities, selection = _probability_draws(result, data, prediction_draws)

    def describe(values, prefix):
        lower, upper = np.quantile(values, [.025, .975])
        return {f'{prefix}_mean': float(np.mean(values)),
                f'{prefix}_eti_lower': float(lower), f'{prefix}_eti_upper': float(upper)}

    effects = []
    for predictor in predictors:
        endpoints = []
        for value in (0, 1):
            grid = data.copy()
            grid[predictor] = value
            draws, selected = _probability_draws(result, grid, prediction_draws)
            if selected != selection:
                raise ValueError('Endpoint summaries require matched posterior draws.')
            endpoints.append(draws)
        for role in ('proposer', 'recipient', 'Both'):
            rows = data if role == 'Both' else data.loc[data.focal_role.eq(role)]
            if rows.empty:
                continue
            means = {}
            groups = rows.groupby('llm', observed=True).indices
            for llm in sort_llms(rows.llm.unique().tolist()):
                positions = rows.index.to_numpy()[groups[llm]]
                means[llm] = np.stack([draws[:, positions].mean(axis=1) for draws in endpoints])
            means['Overall'] = np.stack(list(means.values())).mean(axis=0)
            for llm, (p0, p1) in means.items():
                subset = rows if llm == 'Overall' else rows.loc[rows.llm.eq(llm)]
                effects.append({
                    'outcome': outcome, 'predictor': predictor, 'focal_role': role, 'llm': llm,
                    'n': len(subset), 'n_predictor_0': int(subset[predictor].eq(0).sum()),
                    'n_predictor_1': int(subset[predictor].eq(1).sum()),
                    **describe(100 * p0, 'probability_0_pct'),
                    **describe(100 * p1, 'probability_1_pct'),
                    **describe(100 * (p1 - p0), 'change_pp'),
                })

    # The full 0/1 x 0/1 table exposes empty cells that an adjusted contrast
    # can nevertheless predict. Do not treat those predictions as observed data.
    support_index = pd.MultiIndex.from_product(
        [sort_llms(data.llm.unique().tolist()), ['proposer', 'recipient'], [0, 1], [0, 1]],
        names=['llm', 'focal_role', self_var, pred_var])
    support = data.groupby(list(support_index.names), observed=True).size().reindex(
        support_index, fill_value=0).rename('n').reset_index()

    replicated = np.random.default_rng(seed).binomial(1, probabilities)
    data['prediction_agrees_with_self'] = data[self_var].eq(data[pred_var])
    groupings = {
        'llm_role': ['llm', 'focal_role'],
        'llm_role_assessments': ['llm', 'focal_role', self_var, pred_var],
        'coplayer_role': ['coplayer_llm', 'focal_role'],
        'game_role': ['game_id', 'focal_role'],
        'agreement_role': ['focal_role', 'prediction_agrees_with_self'],
    }
    checks = []
    for view, columns in groupings.items():
        for keys, positions in data.groupby(columns, observed=True, sort=True).indices.items():
            rates = 100 * replicated[:, positions].mean(axis=1)
            lower, upper = np.quantile(rates, [.025, .975])
            actual = float(100 * observed[positions].mean())
            checks.append({
                'view': view, **dict(zip(columns, keys)), 'n': len(positions),
                'observed_pct': actual,
                'fitted_pct_mean': float(100 * probabilities[:, positions].mean()),
                'predictive_lower_95_pct': float(lower), 'predictive_upper_95_pct': float(upper),
                'outside_predictive_95': bool(actual < lower or actual > upper),
            })

    accuracy = []
    if len(predictors) == 2:
        own, predicted = data[self_var].to_numpy(), data[pred_var].to_numpy()
        same = own == predicted
        hit_self = np.where(own[None, :] == 1, probabilities, 1 - probabilities)
        hit_pred = np.where(predicted[None, :] == 1, probabilities, 1 - probabilities)
        for role in ('proposer', 'recipient', 'Both'):
            role_rows = data if role == 'Both' else data.loc[data.focal_role.eq(role)]
            for llm in [*sort_llms(role_rows.llm.unique().tolist()), 'Overall']:
                rows = role_rows if llm == 'Overall' else role_rows.loc[role_rows.llm.eq(llm)]
                positions = rows.index.to_numpy()
                if not len(positions):
                    continue
                disagreement = positions[~same[positions]]
                measures = {
                    'shared_right_pct': (hit_self * same)[:, positions].mean(axis=1),
                    'projection_only_right_pct': (hit_self * ~same)[:, positions].mean(axis=1),
                    'prediction_only_right_pct': (hit_pred * ~same)[:, positions].mean(axis=1),
                    'projection_accuracy_pct': hit_self[:, positions].mean(axis=1),
                    'prediction_accuracy_pct': hit_pred[:, positions].mean(axis=1),
                    'prediction_minus_projection_pp': (hit_pred - hit_self)[:, positions].mean(axis=1),
                }
                if len(disagreement):
                    measures['disagreement_prediction_accuracy_pct'] = hit_pred[:, disagreement].mean(axis=1)
                accuracy.append({
                    'focal_role': role, 'llm': llm, 'n': len(positions), 'n_disagreement': len(disagreement),
                    **{key: value for measure, draws in measures.items()
                       for key, value in describe(100 * draws, measure).items()},
                })

    effects, checks, accuracy = pd.DataFrame(effects), pd.DataFrame(checks), pd.DataFrame(accuracy)
    output = Path(save_path) / 'glms' / glmm_name / 'results'
    output.mkdir(parents=True, exist_ok=True)
    effects.to_csv(output / 'coplayer_effects.csv', index=False)
    support.to_csv(output / 'coplayer_predictor_support.csv', index=False)
    checks.to_csv(output / 'coplayer_predictive_checks.csv', index=False)
    if not accuracy.empty:
        accuracy.to_csv(output / 'coplayer_accuracy.csv', index=False)
    metadata = {
        'formula': str(model.formula), 'resolved_model_and_priors': str(model),
        'outcome': outcome, 'predictors': list(predictors), 'n_fitted_rows': len(data),
        'family': model.family.name, 'link': model.family.link['p'].name,
        'point_estimate': 'Posterior mean', 'interval': '95% equal-tailed',
        'effect_weighting': 'Observed fitted rows within LLM and role; Overall gives LLMs equal weight. Both retains each LLM\'s observed role mix.',
        'accuracy_weighting': 'Observed fitted rows within each reported group, including Overall.',
        'prediction_scope': 'Predictor set to 0 and 1 on fitted rows; other predictor, roles and identities held fixed; fitted group effects included.',
        'predictive_scope': 'Replicated majority outcomes on fitted rows; conditional in-sample checks.',
        'predictive_groupings': groupings, 'predictive_seed': seed,
        'prediction_draws': len(probabilities), **selection,
        'reporting_versions': {p: version(p) for p in ('bambi', 'pymc', 'formulae', 'arviz', 'numpy', 'pandas')},
    }
    (output / 'coplayer_summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    data.drop(columns='prediction_agrees_with_self')[
        ['game_id', 'proposal_id', 'focal_role', 'llm', 'coplayer_llm', self_var, pred_var, outcome]
    ].to_csv(output / 'coplayer_retained_rows.csv', index=False)
    return {'effects': effects, 'checks': checks, 'accuracy': accuracy,
            'outcome': outcome, 'predictors': list(predictors)}
