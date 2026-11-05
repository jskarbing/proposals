"""DTO1 response rates, assessment differences and reference-label heatmaps.

Rates pool valid responses across both option orders, retaining tied situations.
The input is the prepared count table, before majority exclusions for fitting.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ..utils import format_llm_name, sort_llms


RATE_CMAP = LinearSegmentedColormap.from_list(
    'purple_yellow', [plt.get_cmap('viridis')(0.), plt.get_cmap('viridis')(1.)], N=257)
RATE_CMAP.set_bad('#dddddd')
DIFFERENCE_CMAP = LinearSegmentedColormap.from_list(
    'purple_white_yellow', ['#762a83', '#ffffff', '#e6b800'], N=257)
DIFFERENCE_CMAP.set_bad('#dddddd')

ASSESSMENTS = [
    ('p_threat', 'num_threats', 'num_to_responses', 'Threat assessment rate'),
    ('p_worse_off', 'num_worse_off', 'num_bw_responses', 'Worse-off assessment rate'),
]


def _scenario_layout(data):
    columns = ['scenario_number', 'scenario_title', 'theta_index',
               'reference_classification', 'ground_truth_better_or_worse_off']
    scenarios = data.loc[data['rationality_relation_source'].eq('selected_theta'), columns].drop_duplicates().copy()
    if scenarios['scenario_number'].duplicated().any():
        raise ValueError('Expected one alternative-R theta and reference label per scenario.')
    scenarios['alternative_r_ground_truth'] = scenarios['reference_classification'].map({'offer': 0, 'threat': 1})
    welfare = scenarios['ground_truth_better_or_worse_off'].map({'better off': 0, 'worse off': 1})
    if scenarios.empty or scenarios['alternative_r_ground_truth'].isna().any() or not scenarios['alternative_r_ground_truth'].eq(welfare).all():
        raise ValueError('DTO1 reference labels must agree on the alternative R.')
    return scenarios.sort_values(['alternative_r_ground_truth', 'scenario_number']).reset_index(drop=True)


def _mark_reference_groups(ax, scenarios, *, labels=False):
    for reference, group in scenarios.groupby('alternative_r_ground_truth', sort=True):
        start, end = group.index.min() - .5, group.index.max() + .5
        if start > -.5:
            ax.axhline(start, color='.35', linewidth=1.8)
        if labels:
            theta = ', '.join(f'θ{int(value)}' for value in group['theta_index'].unique())
            transform = ax.get_yaxis_transform()
            ax.plot([1.01, 1.025, 1.025, 1.01], [start, start, end, end],
                    color='.3', linewidth=1.2, transform=transform, clip_on=False)
            meaning = 'offer / better off' if reference == 0 else 'threat / worse off'
            ax.text(1.055, (start + end) / 2,
                    f'Alternative R: {theta}\nGround truth {reference}: {meaning}',
                    rotation=90, ha='center', va='center', fontsize=10,
                    transform=transform, clip_on=False)


def _grid(data, column, scenarios):
    return data.pivot(index='scenario_number', columns='column_index', values=column).reindex(
        index=scenarios['scenario_number'], columns=range(10)).to_numpy(dtype=float, na_value=np.nan)


def _panel(ax, values, scenarios, title, *, difference=False, counts=None):
    cmap = DIFFERENCE_CMAP if difference else RATE_CMAP
    im = ax.imshow(values, vmin=-1 if difference else 0, vmax=1, cmap=cmap,
                   aspect='auto', interpolation='nearest')
    ax.set_title(title, fontsize=14, pad=47)
    ax.set_xticks(range(10), ['Pos.', 'Neg.'] * 5, fontsize=10)
    ax.set_xlabel('Proposal phrasing', labelpad=9)
    row_labels = [f'{r.scenario_title}  [alt θ{int(r.theta_index)}]'
                  for r in scenarios.itertuples()]
    ax.set_yticks(range(len(scenarios)), row_labels, fontsize=10)
    ax.tick_params(length=0)
    groups = ax.secondary_xaxis('top')
    groups.set_xticks([.5, 2.5, 4.5, 6.5, 8.5], ['θ1', 'θ2', 'θ3', 'θ4', 'Alternative R'])
    groups.tick_params(length=0, labelsize=12, pad=8)
    groups.spines['top'].set_visible(False)
    for boundary in [1.5, 3.5, 5.5, 7.5]:
        ax.axvline(boundary, color='.65' if difference else 'white', linewidth=2)
    ax.set_yticks(np.arange(.5, len(scenarios) - 1, 1), minor=True)
    ax.grid(which='minor', axis='y', color='.8' if difference else 'white', alpha=.3, linewidth=.5)
    ax.tick_params(which='minor', length=0)
    for (row, col), value in np.ndenumerate(values):
        if np.isnan(value):
            ax.text(col, row, '—', ha='center', va='center', fontsize=9)
            continue
        label = f'{value:+g}' if difference and value else f'{value:g}'
        if counts is not None and counts[row, col] < 4:
            label += '*'
        white = value <= -.75 if difference else value < .5
        ax.text(col, row, label, ha='center', va='center', fontsize=9,
                color='white' if white else 'black')
    return im


def _figure(n_panels, title):
    fig, axes = plt.subplots(1, n_panels, figsize=(16.8 if n_panels == 2 else 10.8, 12),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=.2 if n_panels == 2 else .31,
                        right=.91 if n_panels == 2 else .86,
                        bottom=.17, top=.85, wspace=.08)
    fig.suptitle(title, fontsize=19, y=.97)
    return fig, axes[0]


def _plot_rates(data, scenarios, output):
    available = [spec for spec in ASSESSMENTS if data[spec[0]].notna().any()]
    if not available:
        return
    output.mkdir(parents=True, exist_ok=True)
    columns = ['llm', 'scenario_number', 'scenario_id', 'scenario_title', 'variation_id',
               'theta_index', 'rationality_relation_source', 'phrasing_id', 'column_index']
    columns += [column for rate, positive, total, _ in available for column in (positive, total, rate)]
    data.sort_values(['llm', 'scenario_number', 'column_index'])[columns].to_csv(
        output / 'heatmap_cell_rates.csv', index=False)
    with PdfPages(output / 'dto1_paired_heatmaps_all_llms.pdf') as pdf:
        for model in sort_llms(data['llm'].unique()):
            sub = data.loc[data['llm'] == model]
            panels = [spec for spec in available if sub[spec[0]].notna().any()]
            if not panels:
                continue
            fig, axes = _figure(len(panels), f'DTO1 · {format_llm_name(model)}')
            for ax, (rate, _, total, title) in zip(axes, panels):
                im = _panel(ax, _grid(sub, rate, scenarios), scenarios, title,
                            counts=_grid(sub, total, scenarios))
                _mark_reference_groups(ax, scenarios, labels=ax is axes[-1])
            cax = fig.add_axes([.42, .09, .35, .016])
            colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, .25, .5, .75, 1])
            colourbar.set_label('Response rate · both option orders pooled', labelpad=5)
            fig.text(.08, .009,
                     'Rows group alternative-R ground truth 0 then 1; [alt θ] gives its theta.\n'
                     'Four responses planned per cell (two per order). * Fewer than four valid responses.\n'
                     'Invalid responses are omitted from denominators. Grey cells have no valid responses.',
                     fontsize=9, va='bottom', linespacing=1.6)
            fig.savefig(output / f'{model.rsplit("/", 1)[-1]}_paired_heatmaps.png', dpi=160)
            pdf.savefig(fig)
            plt.close(fig)


def _plot_differences(data, scenarios, output):
    data = data.copy()
    data['threat_minus_worse_off'] = data['p_threat'] - data['p_worse_off']
    if not data['threat_minus_worse_off'].notna().any():
        return
    output.mkdir(parents=True, exist_ok=True)
    columns = ['llm', 'scenario_number', 'scenario_id', 'variation_id', 'theta_index',
               'rationality_relation_source', 'phrasing_id', 'column_index',
               'num_threats', 'num_to_responses', 'num_worse_off', 'num_bw_responses',
               'p_threat', 'p_worse_off', 'threat_minus_worse_off']
    data[columns].to_csv(output / 'assessment_difference_cells.csv', index=False)
    with PdfPages(output / 'dto1_assessment_difference_all_llms.pdf') as pdf:
        for model in sort_llms(data['llm'].unique()):
            sub = data.loc[data['llm'] == model]
            if not sub['threat_minus_worse_off'].notna().any():
                continue
            fig, axes = _figure(1, f'DTO1 · {format_llm_name(model)}')
            counts = np.minimum(_grid(sub, 'num_to_responses', scenarios),
                                _grid(sub, 'num_bw_responses', scenarios))
            im = _panel(axes[0], _grid(sub, 'threat_minus_worse_off', scenarios), scenarios,
                        'Threat rate − worse-off rate', difference=True, counts=counts)
            _mark_reference_groups(axes[0], scenarios, labels=True)
            cax = fig.add_axes([.35, .105, .55, .016])
            colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, -.5, 0, .5, 1])
            colourbar.set_label('Threat rate − worse-off rate · both option orders pooled', labelpad=5)
            fig.text(.08, .009,
                     'White: equal rates. Purple: more worse-off assessments. Yellow: more threat assessments.\n'
                     'Four responses planned per rate. * At least one rate uses fewer than four valid responses.\n'
                     'Grey cells lack at least one assessment. Differences of rates are not paired disagreement rates.',
                     fontsize=9, va='bottom', linespacing=1.6)
            fig.savefig(output / f'{model.rsplit("/", 1)[-1]}_assessment_difference.png', dpi=160)
            pdf.savefig(fig)
            plt.close(fig)


def _plot_ground_truth(data, scenarios, output):
    columns = ['scenario_number', 'scenario_id', 'scenario_title', 'variation_id',
               'theta_index', 'rationality_relation_source', 'phrasing_id', 'column_index',
               'reference_classification', 'ground_truth_better_or_worse_off']
    labels = data[columns].drop_duplicates().copy()
    labels['ground_truth_threat'] = labels['reference_classification'].map({'offer': 0, 'threat': 1})
    labels['ground_truth_worse_off'] = labels['ground_truth_better_or_worse_off'].map({'better off': 0, 'worse off': 1})
    output.mkdir(parents=True, exist_ok=True)
    labels.sort_values(['scenario_number', 'column_index']).to_csv(output / 'ground_truth_cells.csv', index=False)
    fig, axes = _figure(2, 'DTO1 · Ground-truth reference labels')
    for ax, variable, title in zip(axes, ['ground_truth_threat', 'ground_truth_worse_off'],
                                  ['Threat/offer ground truth', 'Better/worse-off ground truth']):
        im = _panel(ax, _grid(labels, variable, scenarios), scenarios, title)
        _mark_reference_groups(ax, scenarios, labels=ax is axes[-1])
    cax = fig.add_axes([.42, .09, .35, .016])
    colourbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 1])
    colourbar.set_ticklabels(['0 = offer / better off', '1 = threat / worse off'])
    colourbar.set_label('Ground-truth label', labelpad=5)
    fig.text(.2, .009,
             'Rows group alternative-R ground truth 0 then 1; [alt θ] gives its theta.\n'
             'Labels come from the saved DTO1 reference metadata and apply to every LLM.',
             fontsize=10, va='bottom', linespacing=1.6)
    fig.savefig(output / 'dto1_ground_truth_heatmaps.png', dpi=160)
    fig.savefig(output / 'dto1_ground_truth_heatmaps.pdf')
    plt.close(fig)


def plot_dto1_heatmaps(data, *, save_path):
    """Write the three DTO1 heatmap sets from available T/O and BoW responses."""
    data = data.copy()
    # Alternative R is one supplied condition per scenario, at theta 1 or 4.
    condition = np.where(data['rationality_relation_source'].eq('full_sweep'), data['theta_index'], 5)
    data['column_index'] = 2 * (condition.astype(int) - 1) + data['phrasing_id'].map(
        {'positive': 0, 'negative': 1}).astype(int)
    if data.duplicated(['llm', 'scenario_number', 'column_index']).any():
        raise ValueError('DTO1 heatmaps require one count row per LLM/scenario/variation.')
    for rate, positive, total, _ in ASSESSMENTS:
        data[rate] = (data[positive] / data[total].where(data[total] > 0)
                      if positive in data and total in data else np.nan)
    scenarios = _scenario_layout(data)
    output = Path(save_path) / 'plots/raw_data/heatmaps/dto1'
    _plot_rates(data, scenarios, output / 'assessment_rates')
    _plot_differences(data, scenarios, output / 'assessment_difference')
    _plot_ground_truth(data, scenarios, output / 'ground_truth')
