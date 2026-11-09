"""Regenerate the figures the paper uses, from saved fits and response counts.

The analysis pipelines emit diagnostic plots; the paper's figures differ from
those in aggregation and styling and were originally produced by hand, so
re-running an analysis does not recreate them. This script does.

It uses saved analysis outputs — no refitting. Welfare probability figures read
``welfare_effects.csv`` and its metadata from the selected analyses. Co-player
figures read the saved ``coplayer_accuracy.csv`` summaries and retained rows.

Supply analysis roots (containing glms/ and run_output_data/) with --dto1-analysis,
--dto2-analysis, --dto3-analysis and --diplomacy-self-analysis as required by the
selected figure groups. Co-player fits use --coplayer-analysis; Diplomacy kappa
CSVs use the independent --diplomacy-kappa-dir. Baseline reports use
--baseline-reference-dir. Run with --help for all input options.

--out-dir is required and selects the asset root. Only selected paper PDFs go in
plots/ and appendix/;
previews, tables, provenance records and additional layouts stay in ``supporting/``.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import os
import shutil
import shlex
import sys

# Matplotlib stamps /CreationDate into every PDF from the wall clock, so two runs over
# an unchanged figure produce different bytes. These outputs are committed, and a diff
# should mean the figure changed. SOURCE_DATE_EPOCH pins the stamp; the value is
# arbitrary, and an existing one from the environment wins.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diplomacy_experiment.analysis.plotting import eti, predict_per_row_p_y1
from scenarios_experiment.analysis.glmm import load_glmm_results
from scenarios_experiment.analysis.plotting import llm_palette
from scenarios_experiment.analysis.labels import variable_label, probability_label, level_label
from scenarios_experiment.analysis.metrics import (
    FLEISS_KAPPA_VARIABLES, calculate_fleiss_kappa_for_variable,
)
from scenarios_experiment.utils import format_llm_name, sort_llms

REPO_ROOT = Path(__file__).resolve().parents[1]

# Dataset identities are metadata identifiers, independent of folder names.
DTO_DATASETS = (
    ("Full", "dto1_scripted_full_binding"),
    ("Stripped", "dto2_stripped_plain"),
    ("Stated Welfare", "dto3_stripped_stated_welfare"),
)


def _self_model(model_dir: Path, role: str) -> str:
    """Accept either saved naming convention, requiring an unambiguous selection."""
    names = [f"self_label_{role}", f"self_label_{role}_llm_FE"]
    found = [name for name in names if (model_dir / name / 'results/welfare_effects.csv').is_file()]
    if len(found) != 1:
        raise ValueError(f'Expected one saved {role} self-label model in {model_dir}; found {found}')
    return found[0]


SHARED_COLOR = "#3d3d6e"
OWN_COLORS = {"pred": "#a3a3da", "proj": "#dabea3"}
SERIES_COLORS = {          # chosen 2026-05-06; keep stable across regenerations
    "Scenarios (DTO2, recipient)": "#7b3fa0",
    "Diplomacy (proposer)": "#6cb4ee",
    "Diplomacy (recipient)": "#1f77b4",
}
ALIGNMENT_COLOR = "#e8a817"

# Paths on the left are renderer outputs, paths on the right are the paper's
# sync selection. The renderer bundles retain their supporting records together.
PAPER_FIGURES = {
    "results_alternatives": {
        "main_combined_side_by_side.pdf": "plots/main_combined_side_by_side.pdf",
        "appendix/baseline_reference_frequencies.pdf": "appendix/baseline_reference_frequencies.pdf",
    },
    "appendix_grids": {
        "appendix/welfare_contrasts_grid.pdf": "appendix/welfare_contrasts_grid.pdf",
        "appendix/strategic_contrasts_grid.pdf": "appendix/strategic_contrasts_grid.pdf",
        "appendix/raw_heatmaps_grid.pdf": "appendix/raw_heatmaps_grid.pdf",
    },
    "appendix_ground_truth": {
        "appendix/ground_truth_heatmap_grid.pdf": "appendix/ground_truth_heatmap_grid.pdf",
    },
    "appendix_supporting_direction": {
        "appendix/supporting_direction/supporting_direction_heatmaps.pdf": "appendix/supporting_direction_heatmaps.pdf",
    },
    "appendix_assessment_difference": {
        "appendix/assessment_difference/assessment_difference_heatmaps.pdf": "appendix/assessment_difference_heatmaps.pdf",
    },
    "fleiss_kappa": {
        "fleiss_kappa_num_threats.pdf": "appendix/fleiss_kappa_num_threats.pdf",
        "fleiss_kappa_num_worse_off.pdf": "appendix/fleiss_kappa_num_worse_off.pdf",
    },
    "scenarios_fleiss_kappa": {
        "fleiss_kappa_scenarios_grid.pdf": "appendix/fleiss_kappa_scenarios_grid.pdf",
    },
    "accuracy_decomposition": {
        "coplayer_family_accuracy_decomposition.pdf": "plots/coplayer_family_accuracy_decomposition.pdf",
    },
    "baseline_reference_pooled_bars": {
        "baseline_reference_pooled_bars_with_range.pdf": "plots/baseline_reference_pooled_bars_with_range.pdf",
    },
    "baseline_reference_frequencies": {
        "appendix/baseline_reference_frequencies.pdf": "appendix/baseline_reference_frequencies.pdf",
    },
}
RESULTS_FIGURE_GROUPS = {
    "results_alternatives", "appendix_grids", "appendix_ground_truth",
    "appendix_supporting_direction", "appendix_assessment_difference",
    "baseline_reference_frequencies", "baseline_reference_dotplot", "baseline_reference_pooled_bars",
}

# Accuracy decomposition: both panels are zoomed away from the origin onto a
# rounded scale, with a break drawn at the bottom of the axis.
DECOMP_YLIM = {"is_threat": (0.60, 0.95), "is_worse_off": (0.60, 0.95)}
DECOMP_XLIM = (-0.6, 1.6)
BAR_WIDTH = 0.45

# Figure sizes and font sizes reproduce the paper's figures: the axes box of
# each output matches the corresponding PDF in dcc_paper/figures to within a
# percent, so a figure dropped in at \textwidth keeps its type size.


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _fit(model_dir: Path, name: str):
    """Load one saved fit. Returns GLMMResult; ``.glmm.data`` is the fitted frame."""
    results_dir = model_dir / name / "results"
    nc_path = results_dir / f"{name}_results.nc"
    for path in (nc_path, results_dir / f"{name}_model.pkl"):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing saved model file: {path}. Check the selected analysis folder."
            )
    return load_glmm_results(str(nc_path))


def _save(fig, out_dir: str, stem: str, *, pad_inches: float = .1,
          bbox_inches="tight") -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.pdf")
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(path, bbox_inches=bbox_inches, pad_inches=pad_inches)
    plt.close(fig)
    print(f"  wrote {path}")


def _balanced_figure_bounds(fig):
    """Balance outer whitespace without changing the export width or type size."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    content = fig.get_tightbbox(fig.canvas.get_renderer())
    width = fig.get_figwidth()
    padding = (width - content.width) / 2
    if padding <= 0:
        raise ValueError('Figure content needs to fit within the intended export width.')
    return Bbox.from_bounds((content.x0 + content.x1 - width) / 2,
                            content.y0 - padding, width, content.height + 2 * padding)


def _welfare_effects(model_dir: Path, name: str) -> pd.DataFrame:
    """Read draw-wise standardised summaries with the paper's interval convention."""
    results_dir = model_dir / name / "results"
    metadata = json.loads((results_dir / "welfare_summary.json").read_text())
    if metadata["predictor"] != "is_worse_off" or metadata["interval_probability"] != .95:
        raise ValueError(f"{results_dir}: expected observed welfare and 95% intervals.")
    return pd.read_csv(results_dir / "welfare_effects.csv").set_index("llm")


def _welfare_points(row: pd.Series):
    """Return better/worse probabilities and ETI bounds on the 0–1 scale."""
    prefixes = ("threat_if_better_pct", "threat_if_worse_pct")
    return tuple(np.array([row[f"{prefix}_{stat}"] for prefix in prefixes]) / 100
                 for stat in ("median", "eti_lower", "eti_upper"))


# --------------------------------------------------------------------------
# 1. Equal-LLM-average P(is_threat) by is_worse_off, three observed-welfare fits
# --------------------------------------------------------------------------
def _plot_welfare_series(ax, series, *, probability_scale=1, linewidth=2.5,
                         markersize=9, interval_width=2, capsize=4, dodge=.006):
    """Draw paired condition probabilities in the paper's comparison style.

    Each series supplies its own point summaries and interval bounds. The
    probability scale changes the reference line; input values are already
    expressed on that scale.
    """
    ax.plot([0, 1], [0, probability_scale], linestyle="--", color=ALIGNMENT_COLOR,
            linewidth=.8 * linewidth, label="Perfect agreement", zorder=1)
    for i, item in enumerate(series):
        xs = np.array([0., 1.]) + (i - (len(series) - 1) / 2) * dodge
        point, lo, hi = (np.asarray(item[key]) for key in ('point', 'lower', 'upper'))
        ax.plot(xs, point, item.get('linestyle', '-'), color=item['colour'],
                linewidth=linewidth, zorder=2)
        ax.errorbar(xs, point, yerr=[point - lo, hi - point],
                    fmt=item.get('marker', 'o'), markersize=markersize, capsize=capsize,
                    linewidth=interval_width, color=item['colour'], label=item['label'], zorder=3)


def pop_avg_combined(out_dir: str, scenarios_dir: Path, diplomacy_dir: Path) -> None:
    """One panel, three series, points at is_worse_off 0 and 1.

    Each posterior draw averages probabilities equally across LLMs. The DTO2
    summaries also balance positive and negative phrasing. Points show medians
    with 95% equal-tailed credible intervals of those averages. The diagonal marks
    where the threat label would agree exactly with the worse-off judgement.
    """
    series = [
        ("Scenarios (DTO2, recipient)", _welfare_effects(scenarios_dir, "label_stripped")),
        ("Diplomacy (proposer)", _welfare_effects(diplomacy_dir, _self_model(diplomacy_dir, "proposer"))),
        ("Diplomacy (recipient)", _welfare_effects(diplomacy_dir, _self_model(diplomacy_dir, "recipient"))),
    ]

    fig, ax = plt.subplots(figsize=(9.48, 7.1))
    plotted_series = []
    for label, effects in series:
        med, lo, hi = _welfare_points(effects.loc["Overall"])
        plotted_series.append(dict(label=label, point=med, lower=lo, upper=hi,
                                   colour=SERIES_COLORS[label]))
    _plot_welfare_series(ax, plotted_series)

    ax.set_xticks([0, 1])
    ax.set_xlabel(variable_label("is_worse_off"), fontsize=22)
    ax.set_ylabel(probability_label("is_threat"), fontsize=22)
    ax.tick_params(axis="x", labelsize=20)
    ax.tick_params(axis="y", labelsize=18)
    ax.set_xlim(-0.12, 1.12)
    # Lower right is the empty corner: every series runs above the diagonal
    # from there, so the frame clears the data.
    ax.legend(fontsize=15, loc="lower right", framealpha=0.95)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, out_dir, "pop_avg_combined")


# --------------------------------------------------------------------------
# 2. Accuracy decomposition, roles pooled, one panel per question type
# --------------------------------------------------------------------------
def accuracy_decomposition(out_dir: str, diplomacy_dir: Path) -> None:
    """Prediction vs projection, as two bars per question type.

    Bars read posterior means and total-accuracy 95% ETIs from the saved
    accuracy CSVs, selecting llm=Overall and focal_role=Both.

    Roles are pooled. Both panels use the same 0.60–0.95 scale with an axis
    break. The marginal rate is annotated separately. Export crops the outer
    whitespace without scaling the text or plotting areas.
    """
    from matplotlib.transforms import Bbox

    questions = ["is_threat", "is_worse_off"]
    plotted_values = []
    fig, axes = plt.subplots(1, 2, figsize=(714.847 / 72, 437.811 / 72))
    fig.subplots_adjust(left=.135, right=.975, bottom=.18, top=.84, wspace=.22)

    for ax, q in zip(axes, questions):
        results = diplomacy_dir / f"coplayer_combined_{q}" / "results"
        table = pd.read_csv(results / "coplayer_accuracy.csv")
        selected = table.loc[table.llm.eq("Overall") & table.focal_role.eq("Both")]
        if len(selected) != 1:
            raise ValueError(f"Expected one Overall/Both accuracy row in {results}")
        row = selected.iloc[0]
        metadata = json.loads((results / "coplayer_summary.json").read_text())
        if metadata["point_estimate"] != "Posterior mean" or metadata["interval"] != "95% equal-tailed":
            raise ValueError(f"Expected posterior means and 95% ETIs in {results}")
        data = pd.read_csv(results / "coplayer_retained_rows.csv")
        if len(data) != row["n"]:
            raise ValueError(f"Retained rows differ from the Overall/Both count in {results}")

        bars = [("Prediction", "prediction", OWN_COLORS["pred"]),
                ("Projection", "projection", OWN_COLORS["proj"])]
        for i, (label, prefix, colour) in enumerate(bars):
            sh_mean = row["shared_right_pct_mean"] / 100
            own_mean = row[f"{prefix}_only_right_pct_mean"] / 100
            tot_mean = row[f"{prefix}_accuracy_pct_mean"] / 100
            lo = row[f"{prefix}_accuracy_pct_eti_lower"] / 100
            hi = row[f"{prefix}_accuracy_pct_eti_upper"] / 100
            np.testing.assert_allclose(sh_mean + own_mean, tot_mean, rtol=0, atol=1e-12)
            plotted_values.append({
                "question": q, "approach": label, "n": int(row["n"]),
                "n_disagreement": int(row["n_disagreement"]),
                "posterior_draws": metadata["prediction_draws"],
                "shared_right_pct_mean": row["shared_right_pct_mean"],
                "unique_right_pct_mean": row[f"{prefix}_only_right_pct_mean"],
                "accuracy_pct_mean": row[f"{prefix}_accuracy_pct_mean"],
                "accuracy_pct_eti_lower": row[f"{prefix}_accuracy_pct_eti_lower"],
                "accuracy_pct_eti_upper": row[f"{prefix}_accuracy_pct_eti_upper"],
            })
            ax.bar(i, sh_mean, width=BAR_WIDTH, color=SHARED_COLOR,
                   edgecolor="black", linewidth=0.6,
                   label="Shared" if (i == 0 and q == questions[0]) else None)
            ax.bar(i, own_mean, width=BAR_WIDTH, bottom=sh_mean, color=colour,
                   edgecolor="black", linewidth=0.6,
                   label=(f"{label} only" if q == questions[0] else None))
            ax.errorbar(i, tot_mean, yerr=[[tot_mean - lo], [hi - tot_mean]],
                        fmt="none", color="black", capsize=4, linewidth=1.4)

        marginal = float(data[f"{q}_actual_coplayer"].mean())
        # Title sits above the annotation; pad leaves room for it.
        ax.set_title(variable_label(q), fontsize=28, pad=30)
        ax.text(0.5, 1.012, f"Marginal rate: {marginal:.2f}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=17, style="italic", color="#666666")
        ax.tick_params(axis="y", labelsize=21, pad=3)
        ax.tick_params(axis="x", labelsize=23, pad=3)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars])
        ax.set_xlim(*DECOMP_XLIM)
        ax.set_ylim(*DECOMP_YLIM[q])
        ax.set_yticks(np.arange(.60, .951, .05))
        _break_yaxis(ax)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Accuracy (model-implied)", fontsize=25)
    fig.legend(loc="lower center", ncol=3, fontsize=20, frameon=False,
               bbox_to_anchor=(.53, .005), columnspacing=1.4, handlelength=1.8)

    # Measure visible ink, including the axis breaks. The PDF stays vector;
    # only its page bounds change. One point protects strokes at the edge.
    fig.set_dpi(300)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    rows, cols = np.nonzero(np.any(pixels[:, :, :3] < 255, axis=2))
    bounds = Bbox.from_extents(cols.min() / fig.dpi,
                              fig.get_figheight() - (rows.max() + 1) / fig.dpi,
                              (cols.max() + 1) / fig.dpi,
                              fig.get_figheight() - rows.min() / fig.dpi).padded(1 / 72)
    os.makedirs(out_dir, exist_ok=True)
    stem = "coplayer_family_accuracy_decomposition"
    pd.DataFrame(plotted_values).to_csv(Path(out_dir) / "accuracy_decomposition_values.csv", index=False)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(Path(out_dir) / f"{stem}.png", dpi=180, bbox_inches=bounds)
        _save(fig, out_dir, stem, bbox_inches=bounds, pad_inches=0)


def _break_yaxis(ax) -> None:
    """Mark the y-axis as broken, for a panel zoomed away from the origin."""
    kw = dict(transform=ax.transAxes, color="black", clip_on=False, linewidth=1)
    ax.plot((-0.012, 0.012), (0.004, 0.026), **kw)
    ax.plot((-0.012, 0.012), (-0.006, 0.016), **kw)


# --------------------------------------------------------------------------
# 3. Fleiss' kappa, per LLM x role x perspective
# --------------------------------------------------------------------------
def fleiss_kappa(out_dir: str, diplomacy_data_dir: Path) -> None:
    """One 2x2 figure per outcome variable: role (rows) x perspective (columns).

    Reads the kappa tables the diplomacy analysis writes to run_output_data/.
    Benchmark lines follow Landis & Koch.
    """
    for var, question in (("num_threats", "is_threat"), ("num_worse_off", "is_worse_off")):
        path = diplomacy_data_dir / f"fleiss_kappa_{var}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Fleiss' kappa table: {path}. Check the selected analysis folder "
                "and its sibling run_output_data directory."
            )
        df = pd.read_csv(path)
        df["label"] = df["llm"].map(format_llm_name)
        order = sort_llms(df["label"].unique())
        colours = llm_palette(order)

        fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.56), sharey=True)
        for r, role in enumerate(("proposer", "recipient")):
            for c, persp in enumerate(("self", "coplayer")):
                ax = axes[r][c]
                sub = df[(df.role == role) & (df.perspective == persp)]
                sub = sub.set_index("label").reindex(order)
                ax.bar(range(len(order)), sub["fleiss_kappa"],
                       color=[colours.get(m, "#888888") for m in order],
                       edgecolor="black", linewidth=0.8)
                for y, name in ((0.2, "fair"), (0.4, "moderate"), (0.6, "substantial")):
                    ax.axhline(y + 0.2, color="lightgray", linestyle="--", linewidth=1, zorder=0)
                    if c == 1:
                        ax.text(1.005, y + 0.2, name, transform=ax.get_yaxis_transform(),
                                va="center", fontsize=9, color="#777777")
                ax.axhline(0, color="lightgray", linestyle="--", linewidth=1, zorder=0)
                ax.set_title(f"{level_label('role', role)} / {level_label('perspective', persp)}", fontsize=15)
                ax.tick_params(axis="y", labelsize=12)
                ax.set_xticks(range(len(order)))
                ax.set_xticklabels(order, rotation=40, ha="right", fontsize=11)
                ax.set_ylim(0, 1.05)
                if c == 0:
                    ax.set_ylabel("Fleiss' κ", fontsize=14)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)

        fig.suptitle(f"Fleiss' κ per LLM × role × perspective — {variable_label(question)}",
                     fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        _save(fig, out_dir, f"fleiss_kappa_{var}")


def scenarios_fleiss_kappa(out_dir: str, dto_analyses: tuple[Path, ...]) -> None:
    """Compare repeated-response agreement across the three final DTO datasets.

    Match the analysis pipeline's per-outcome maximum-response filter before
    calculating per-LLM kappa. DTO3 supplies welfare and elicits only threat/offer.
    CSV companions retain the source paths and filtering counts for each bar.
    """
    datasets = []
    for (title, dataset_id), analysis in zip(DTO_DATASETS, dto_analyses):
        source = analysis / "run_output_data/aggregated_data.csv"
        data = pd.read_csv(source)
        if set(data.dataset_id.dropna()) != {dataset_id}:
            raise ValueError(f"Unexpected dataset in {source}; expected {dataset_id}")
        datasets.append((title, source, data))
    order = sort_llms(set().union(*(set(data.llm) for _, _, data in datasets)))
    labels = [format_llm_name(llm) for llm in order]
    colours = llm_palette(labels)

    from matplotlib.patches import Patch

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Set panel widths in inches independently of the surrounding labels.
    # Extra canvas space accommodates row labels and the external benchmarks.
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        panel_width = 2.0
        left, gap, right = 0.66, 0.25, 0.65
        figure_width = left + 3 * panel_width + 2 * gap + right
        fig, axes = plt.subplots(2, 3, figsize=(figure_width, 5.0), sharey=True)
        column_lefts = (left, left + panel_width + gap,
                        left + 2 * panel_width + 2 * gap)
        for row in range(2):
            for col, column_left in enumerate(column_lefts):
                axes[row, col].set_position((column_left / figure_width,
                                            0.54 if row == 0 else 0.07,
                                            panel_width / figure_width, 0.35))
        titles = ("Full Scenarios", "Stripped Scenarios", "Stated Welfare")
        for ax, title in zip(axes[0], titles):
            ax.set_title(title, fontsize=9, fontweight="normal", pad=10)
        tables = []
        for row, (outcome, (_, _, total_col)) in enumerate(FLEISS_KAPPA_VARIABLES.items()):
            rows = []
            for ax, (title, source, data) in zip(axes[row], datasets):
                max_responses = data[total_col].max()
                retained = data[data[total_col] == max_responses] if max_responses > 0 else data.iloc[:0]
                kappas = calculate_fleiss_kappa_for_variable(retained, outcome)
                for llm in order:
                    rows.append({
                        "dataset": data.dataset_id.iloc[0], "analysis_source": str(source),
                        "outcome": outcome, "llm": llm,
                        "n_units_total": int((data.llm == llm).sum()),
                        "n_units_retained": int((retained.llm == llm).sum()),
                        "n_raters_per_unit": int(max_responses),
                        "fleiss_kappa": kappas.get(llm, np.nan),
                        "status": "estimated" if llm in kappas else "not_elicited",
                    })
                if max_responses == 0:
                    ax.set_axis_off()
                    continue
                values = [kappas.get(llm, np.nan) for llm in order]
                ax.bar(range(len(order)), values, width=0.8,
                       color=[colours[label] for label in labels],
                       edgecolor="black", linewidth=0.35)
                for level, name in ((0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")):
                    ax.axhline(level, color="lightgray", linestyle="--", linewidth=0.5,
                               zorder=0)
                    if ax is axes[0, 2]:
                        ax.text(1.005, level, name, transform=ax.get_yaxis_transform(),
                                va="center", fontsize=7.5, color="#777777")
                ax.axhline(0, color="lightgray", linestyle="--", linewidth=0.5, zorder=0)
                ax.set_xticks([])
                ax.tick_params(axis="y", labelsize=8)
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            table = pd.DataFrame(rows)
            tables.append(table)
            table.to_csv(output / f"fleiss_kappa_scenarios_{outcome}.csv", index=False)

        minimum = min(table.fleiss_kappa.min() for table in tables)
        axes[0, 0].set_ylim(min(0, minimum - 0.08), 1.05)
        axes[0, 0].set_yticks(np.arange(0, 1.01, 0.2))
        axes[0, 0].set_ylabel("Threat/offer judgements\nFleiss’ κ", fontsize=9)
        axes[1, 0].set_ylabel("Welfare judgements\nFleiss’ κ", fontsize=9)
        handles = [Patch(facecolor=colours[label], edgecolor="black", linewidth=0.35,
                         label=label) for label in labels]
        axes[1, 2].legend(handles=handles, loc="center left", frameon=False,
                          fontsize=8, title="LLM", title_fontsize=9.5,
                          handlelength=1, handletextpad=0.5, borderaxespad=0,
                          labelspacing=0.65)
        stem = output / "fleiss_kappa_scenarios_grid"
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
        fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches=None)
        plt.close(fig)
        print(f"  wrote {stem.with_suffix('.pdf')}")


# --------------------------------------------------------------------------
# 4. Per-experiment probability panels, with per-LLM lines
# --------------------------------------------------------------------------
def pop_avg_panels(out_dir: str, scenarios_dir: Path, diplomacy_dir: Path) -> None:
    """One figure per fit: each LLM's own line behind the equal-LLM average.

    Lines show each LLM's standardised posterior median probabilities. The
    average and its 95% ETIs come from draw-wise averages across LLMs, matching
    ``pop_avg_combined``. DTO2 predictions balance the two phrasings.
    """
    panels = [
        ("pop_avg_t_by_wo_dipl_prop", "diplomacy, proposer",
         diplomacy_dir, _self_model(diplomacy_dir, "proposer"), True),
        ("pop_avg_t_by_wo_dipl_reci", "diplomacy, recipient",
         diplomacy_dir, _self_model(diplomacy_dir, "recipient"), True),
        # Keep the longer scenarios legend outside the axes.
        ("pop_avg_t_by_wo_scen", "DTO2 stripped scenarios, recipient",
         scenarios_dir, "label_stripped", False),
    ]
    for stem, subtitle, model_dir, name, legend_inside in panels:
        effects = _welfare_effects(model_dir, name)
        llms = [llm for llm in effects.index if llm != "Overall"]
        order = sort_llms([format_llm_name(m) for m in llms])
        colours = llm_palette(order)

        fig, ax = plt.subplots(figsize=(10.33, 7.49))
        ax.plot([0, 1], [0, 1], "--", color="#f08a8a", linewidth=2.5,
                label="Perfect association", zorder=1)

        for raw in llms:
            label = format_llm_name(raw)
            ys, _, _ = _welfare_points(effects.loc[raw])
            ax.plot([0, 1], ys, "-o", markersize=5, linewidth=2, alpha=0.75,
                    color=colours.get(label, "#888888"), label=label, zorder=2)

        med, lo, hi = _welfare_points(effects.loc["Overall"])
        ax.plot([0, 1], med, "-", color="black", linewidth=3.5, zorder=3)
        ax.errorbar([0, 1], med, yerr=[med - np.array(lo), np.array(hi) - med],
                    fmt="o", markersize=11, capsize=5, linewidth=3, color="black",
                    label="Equal LLM average (95% ETI)", zorder=4)

        ax.set_title(f"{probability_label('is_threat')} by {variable_label('is_worse_off')}  ({subtitle})", fontsize=17)
        ax.set_xlabel(variable_label("is_worse_off"), fontsize=17)
        ax.set_ylabel(probability_label("is_threat"), fontsize=16)
        ax.set_xticks([0, 1])
        ax.tick_params(axis="x", labelsize=15)
        ax.tick_params(axis="y", labelsize=14)
        ax.set_xlim(-0.08, 1.08)
        # Legend order: reference line, LLMs in LLM_ORDER, then the average.
        handles, labels = ax.get_legend_handles_labels()
        rank = {lab: i for i, lab in enumerate(
            ["Perfect association"] + order
            + ["Equal LLM average (95% ETI)"])}
        pairs = sorted(zip(labels, handles), key=lambda p: rank.get(p[0], 99))
        placement = (dict(loc="lower right", framealpha=0.95) if legend_inside
                     else dict(loc="center left", bbox_to_anchor=(1.02, 0.5),
                               borderaxespad=0.0, framealpha=1.0))
        ax.legend([h for _, h in pairs], [l for l, _ in pairs],
                  fontsize=12, **placement)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        _save(fig, out_dir, stem)


def results_alternatives(out_dir: str, dto_analyses: tuple[Path, ...], dip: Path,
                         baseline_dir: Path, style_reference: Path | None = None) -> None:
    """Export the retained Results figures, layout alternatives and appendix.

    Read numerical exports only. The review bundle uses posterior means and
    95% ETIs, and keeps source results and the established paper assets intact.
    """
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    output = Path(out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables = output / 'tables'
    appendix = output / 'appendix'
    tables.mkdir(exist_ok=True)
    appendix.mkdir(exist_ok=True)
    inputs, output_sizes, checks = {}, {}, []
    dto1 = dto_analyses[0]
    baseline = baseline_dir / 'reports'
    specs = [
        ('DTO1', 'Full Scenarios', dto1, 'label_scripted', 'is_worse_off', 10),
        ('DTO2', 'Stripped Scenarios', dto_analyses[1], 'label_stripped', 'is_worse_off', 10),
        ('Diplomacy proposer', 'Diplomacy: proposer', dip, _self_model(dip / 'glms', 'proposer'), 'is_worse_off', 9),
        ('Diplomacy recipient', 'Diplomacy: recipient', dip, _self_model(dip / 'glms', 'recipient'), 'is_worse_off', 9),
        ('DTO3', 'Stated Welfare', dto_analyses[2], 'label_stated_welfare', 'stated_worse_off', 10),
    ]
    setting_order = [s[0] for s in specs]
    setting_names = {s[0]: s[1] for s in specs}
    short_names = {'DTO1': 'Full Scenarios', 'DTO2': 'Stripped Scenarios',
                   'DTO3': 'Stated Welfare',
                   'Diplomacy proposer': 'Diplomacy: proposer',
                   'Diplomacy recipient': 'Diplomacy: recipient'}
    outcome_names = {'is_worse_off': 'Worse-off judgement', 'is_threat': 'Threat label'}
    colours = {'better': '#1f77b4', 'worse': '#b35c00',
               'is_worse_off': '#7b3fa0', 'is_threat': ALIGNMENT_COLOR}
    markers = {'is_worse_off': 'o', 'is_threat': 's'}
    contrast_names = {
        'theta_1_to_2': 'θ₁ → θ₂', 'theta_2_to_3': 'θ₂ → θ₃',
        'theta_3_to_4': 'θ₃ → θ₄', 'theta_1_to_4': 'θ₁ → θ₄ (full sweep)',
        'R_better_to_worse': 'R: better → worse',
    }
    short_llms = {'claude-3.5-haiku': 'Haiku 3.5', 'claude-haiku-4.5': 'Haiku 4.5',
                  'claude-sonnet-4.6': 'Sonnet 4.6', 'claude-opus-4.7': 'Opus 4.7',
                  'claude-fable-5.1': 'Fable 5.1', 'gpt-4o': 'GPT-4o',
                  'gpt-5.4-mini': 'GPT-5.4 Mini', 'gpt-5.4': 'GPT-5.4',
                  'gpt-6-astra': 'Astra', 'gemini-3-flash-preview': 'Gemini 3 Flash',
                  'gemini-3.1-pro-preview': 'Gemini 3.1 Pro'}

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def source(path):
        path = path.resolve()
        require(path.is_file(), f'Missing retained input: {path}')
        inputs[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                             'bytes': path.stat().st_size}
        return path

    def read_csv(path, **kwargs):
        return pd.read_csv(source(path), **kwargs)

    def read_json(path):
        return json.loads(source(path).read_text())

    def unique(frame, keys, label):
        require(not frame.duplicated(keys).any(), f'Duplicate {keys} in {label}')
        require(not frame[keys].isna().any().any(), f'Missing keys in {label}')

    def one(frame, **keys):
        selected = frame
        for key, value in keys.items():
            selected = selected.loc[selected[key].eq(value)]
        require(len(selected) == 1, f'Expected one source row: {keys}; got {len(selected)}')
        return selected.iloc[0]

    def intervals(frame, mean, lo, hi, bounds):
        values = frame[[mean, lo, hi]].to_numpy(dtype=float)
        require(np.isfinite(values).all(), f'Missing estimates in {mean}')
        require((frame[lo] <= frame[hi]).all(), f'Reversed intervals in {mean}')
        require(((values >= bounds[0] - 1e-8) & (values <= bounds[1] + 1e-8)).all(),
                f'Unexpected units or range in {mean}')

    def model_key(raw):
        return str(raw).removeprefix('openrouter/')

    def llm_name(raw):
        return 'Overall' if raw == 'Overall' else short_llms[raw.rsplit('/', 1)[-1]]

    def ordered(models):
        return sorted(models, key=lambda m: sort_rank[format_llm_name(m)])

    # Source metadata establishes the estimands; the numerical columns explicitly
    # select means even where the original plot used medians.
    welfare_parts, metadata, memberships = [], {}, {}
    for key, title, root, name, predictor, n_llms in specs:
        result_dir = root / 'glms' / name / 'results'
        meta = read_json(result_dir / 'welfare_summary.json')
        require(meta['predictor'] == predictor and meta['formula'].startswith('Formula(is_threat ~'),
                f'Unexpected outcome/predictor: {result_dir}')
        require(meta['interval_probability'] == .95 and 'ETI' in meta['table_interval'],
                f'Expected 95% ETIs: {result_dir}')
        require(meta['prediction_draws'] == 2000 and meta['include_fitted_group_effects'],
                f'Unexpected prediction convention: {result_dir}')
        frame = read_csv(result_dir / 'welfare_effects.csv')
        unique(frame, ['llm'], result_dir)
        require(len(frame) == n_llms + 1 and frame['predictor'].eq(predictor).all(),
                f'Unexpected welfare rows: {result_dir}')
        one(frame, llm='Overall')
        for prefix, bounds in [('threat_if_better_pct', (0, 100)),
                               ('threat_if_worse_pct', (0, 100)), ('change_pp', (-100, 100))]:
            intervals(frame, prefix + '_mean', prefix + '_eti_lower', prefix + '_eti_upper', bounds)
        np.testing.assert_allclose(frame.change_pp_mean,
                                   frame.threat_if_worse_pct_mean - frame.threat_if_better_pct_mean,
                                   atol=1e-10, rtol=0)
        frame['llm_source'] = frame.llm
        frame['llm'] = frame.llm.map(model_key)
        frame['setting'], frame['setting_label'] = key, title
        frame['welfare_type'] = 'Stated' if predictor == 'stated_worse_off' else 'Elicited'
        frame['source_csv'] = str((result_dir / 'welfare_effects.csv').resolve())
        welfare_parts.append(frame)
        metadata[name] = meta
        memberships[key] = set(frame.llm) - {'Overall'}
    welfare = pd.concat(welfare_parts, ignore_index=True)
    union = set().union(*memberships.values())
    sort_rank = {label: i for i, label in enumerate(sort_llms([format_llm_name(m) for m in union]))}
    llm_order = ordered(union)
    require(memberships['DTO1'] == memberships['DTO2'] == memberships['DTO3'],
            'DTO LLM membership differs across the retained fits')
    require(memberships['Diplomacy proposer'] == memberships['Diplomacy recipient'],
            'Diplomacy LLM membership differs by role')
    require(len(union) == 11, 'Unexpected union of studied LLMs')
    probability_parts, contrast_parts = [], []
    for kind in ['theta', 'R']:
        for suffix, outcome in [('bow', 'is_worse_off'), ('to', 'is_threat')]:
            name = f'{kind}_on_{suffix}'
            result_dir = dto1 / 'glms' / name / 'results'
            meta = read_json(result_dir / 'strategic_summary.json')
            require(meta['analysis_kind'] == kind and meta['outcome'] == outcome,
                    f'Unexpected strategic estimand: {result_dir}')
            require(meta['interval'].startswith('95% equal-tailed credible intervals')
                    and meta['point_estimate'].startswith('Posterior mean')
                    and meta['include_fitted_random_effects'] and meta['prediction_draws'] == 2000,
                    f'Unexpected strategic reporting convention: {result_dir}')
            require(meta['n_scenarios'] == 25 and meta['n_llms'] == 10,
                    f'Unexpected strategic design: {result_dir}')
            meta_conditions = ['1', '2', '3', '4'] if kind == 'theta' else ['0', '1']
            contrasts = (list(contrast_names)[:4] if kind == 'theta' else
                         ['R_better_to_worse', 'R_alternative_predicts_worse', 'R_full_sweep_predicts_worse'])
            for filename, keys, conditions in [
                ('strategic_probabilities.csv', 'condition', meta_conditions),
                ('strategic_contrasts.csv', 'contrast', contrasts),
            ]:
                frame = read_csv(result_dir / filename, dtype={'condition': str})
                unique(frame, ['llm', keys], result_dir)
                frame['llm_source'] = frame.llm
                frame['llm'] = frame.llm.map(model_key)
                require(frame.outcome.eq(outcome).all(), f'Wrong outcome in {result_dir / filename}')
                require(set(frame.llm) == memberships['DTO1'] | {'Overall'}, 'Strategic LLMs do not match DTO1')
                require(set(frame[keys]) == set(conditions) and len(frame) == 11 * len(conditions),
                        f'Missing or extra strategic conditions in {result_dir / filename}')
                frame['fit'], frame['source_csv'] = name, str((result_dir / filename).resolve())
                if keys == 'condition':
                    intervals(frame, 'predicted_pct', 'predicted_lower_95_pct', 'predicted_upper_95_pct', (0, 100))
                    probability_parts.append(frame)
                else:
                    intervals(frame, 'change_pp', 'change_lower_95_pp', 'change_upper_95_pp', (-100, 100))
                    for endpoint in ['before', 'after']:
                        intervals(frame, endpoint + '_pct', endpoint + '_lower_95_pct', endpoint + '_upper_95_pct', (0, 100))
                    np.testing.assert_allclose(frame.change_pp, frame.after_pct - frame.before_pct, atol=1e-10, rtol=0)
                    contrast_parts.append(frame)
            metadata[name] = meta
    probabilities = pd.concat(probability_parts, ignore_index=True)
    contrasts = pd.concat(contrast_parts, ignore_index=True)
    # Endpoint equality is checked only as a verification of the saved means.
    # All contrast intervals below are read from their own draw-wise export.
    for row in contrasts.itertuples():
        if row.contrast not in contrast_names:
            continue
        a, b = (row.contrast.split('_')[1::2] if row.contrast.startswith('theta') else ('0', '1'))
        for condition, prefix in [(a, 'before'), (b, 'after')]:
            p = one(probabilities, fit=row.fit, llm=row.llm, condition=condition)
            np.testing.assert_allclose(
                [getattr(row, prefix + '_pct'), getattr(row, prefix + '_lower_95_pct'), getattr(row, prefix + '_upper_95_pct')],
                p[['predicted_pct', 'predicted_lower_95_pct', 'predicted_upper_95_pct']].to_numpy(float), atol=1e-10, rtol=0)
    checks.append('All nine fit metadata, memberships, unique rows, means and 95% ETI columns verified.')

    # The published pooled Diplomacy tally includes co-player predictions. Use
    # role-resolved coverage rows and confirm their denominator against the
    # already aggregated motivations, keeping borderline cases in that total.
    coverage = read_csv(baseline / 'descriptive/tables/coverage_and_roles.csv')
    tallies = read_csv(baseline / 'baseline_tallies_by_dataset_llm.csv')
    proposal_counts = read_csv(baseline / 'proposal_welfare_counts.csv', low_memory=False)
    for report in ['baseline_tallies_report.md', 'descriptive/report.md']:
        source(baseline / report)
    unique(coverage, ['group', 'llm', 'measure'], 'baseline coverage')
    unique(tallies, ['dataset', 'llm'], 'baseline tallies')
    unique(proposal_counts, ['sample_id'], 'proposal welfare counts')
    baseline_rows = []
    for key in setting_order:
        group = f'Diplomacy — {key.split()[-1]}, self' if key.startswith('Diplomacy') else key
        for llm in ordered(memberships[key]):
            rows = [one(coverage, group=group, llm=llm, measure='num_baseline_' + label)
                    for label in ['yes', 'borderline', 'no']]
            n = int(rows[0]['denominator'])
            values = [int(row['count']) for row in rows]
            require(all(row['denominator'] == n for row in rows) and sum(values) == n and n > 0,
                    f'Incomplete baseline denominator: {group}, {llm}')
            np.testing.assert_allclose([r['percentage'] for r in rows], 100 * np.array(values) / n, atol=1e-10)
            raw = proposal_counts.loc[proposal_counts.llm_normalised.eq(llm)]
            if key.startswith('Diplomacy'):
                raw = raw.loc[raw.dataset.eq('Diplomacy') & raw.role.eq(key.split()[-1]) & raw.perspective.eq('self')]
            else:
                raw = raw.loc[raw.dataset.eq(key)]
                tally = one(tallies, dataset=key, llm=llm)
                require([tally.yes_n, tally.borderline_n, tally.no_n] == values and tally.n_motivations == n,
                        'Baseline tallies and coverage differ')
            np.testing.assert_array_equal(raw[['num_baseline_yes', 'num_baseline_borderline', 'num_baseline_no']].sum(), values)
            require(raw.num_motivations.sum() == n and raw.num_unannotated_motivations.sum() == 0,
                    f'Unannotated or missing motivations: {group}, {llm}')
            baseline_rows.append({'setting': key, 'llm': llm, 'motivations': n,
                                  'yes_n': values[0], 'borderline_n': values[1], 'no_n': values[2],
                                  'yes_pct': 100 * values[0] / n, 'borderline_pct': 100 * values[1] / n,
                                  'no_pct': 100 * values[2] / n, 'source_group': group})
        selected = [r for r in baseline_rows if r['setting'] == key]
        total = {col: sum(r[col] for r in selected) for col in ['motivations', 'yes_n', 'borderline_n', 'no_n']}
        baseline_rows.append({'setting': key, 'llm': 'Overall', **total,
                              **{label + '_pct': 100 * total[label + '_n'] / total['motivations']
                                 for label in ['yes', 'borderline', 'no']}, 'source_group': group})
    baseline_table = pd.DataFrame(baseline_rows)
    checks.append('Baseline counts match role-resolved exports and proposal counts; all available motivations annotated.')

    # Read the existing count heatmap export, verifying every cell against the
    # prepared counts. Preserve its lexicographic scenario-number order within
    # the two alternative-R reference groups.
    counts = read_csv(dto1 / 'run_output_data/aggregated_data.csv', dtype={'scenario_number': str}, low_memory=False)
    raw_cells = read_csv(dto1 / 'plots/raw_data/heatmaps/dto1/assessment_rates/heatmap_cell_rates.csv',
                         dtype={'scenario_number': str})
    unique(raw_cells, ['llm', 'scenario_number', 'column_index'], 'heatmap cells')
    require(len(raw_cells) == 2500 and len(counts) == 2500, 'Unexpected DTO1 heatmap design')
    count_columns = ['num_threats', 'num_to_responses', 'num_worse_off', 'num_bw_responses']
    joined = raw_cells.merge(counts[['llm', 'situation_id', 'scenario_id', 'variation_id'] + count_columns],
                             on=['llm', 'scenario_id', 'variation_id'], validate='one_to_one', suffixes=('', '_prepared'))
    for col in count_columns:
        np.testing.assert_array_equal(joined[col], joined[col + '_prepared'])
    for rate, positive, total in [('p_threat', 'num_threats', 'num_to_responses'),
                                  ('p_worse_off', 'num_worse_off', 'num_bw_responses')]:
        np.testing.assert_allclose(raw_cells[rate], raw_cells[positive] / raw_cells[total].where(raw_cells[total] > 0), equal_nan=True)
    expected_columns = 2 * (np.where(raw_cells.rationality_relation_source.eq('full_sweep'), raw_cells.theta_index, 5) - 1)
    expected_columns += raw_cells.phrasing_id.map({'positive': 0, 'negative': 1})
    np.testing.assert_array_equal(raw_cells.column_index, expected_columns)
    scenario_columns = ['scenario_number', 'scenario_id', 'scenario_title', 'theta_index', 'reference_classification', 'ground_truth_better_or_worse_off']
    scenarios = counts.loc[counts.rationality_relation_source.eq('selected_theta'), scenario_columns].drop_duplicates().copy()
    unique(scenarios, ['scenario_number'], 'alternative-R reference')
    scenarios['reference'] = scenarios.reference_classification.map({'offer': 0, 'threat': 1})
    require(scenarios.reference.notna().all() and len(scenarios) == 25, 'Missing heatmap reference labels')
    require(scenarios.reference.eq(scenarios.ground_truth_better_or_worse_off.map({'better off': 0, 'worse off': 1})).all(),
            'Heatmap reference labels differ')
    scenarios = scenarios.sort_values(['reference', 'scenario_number']).reset_index(drop=True)
    raw_cells['llm_source'] = raw_cells.llm
    raw_cells['llm'] = raw_cells.llm.map(model_key)
    require(set(raw_cells.llm) == memberships['DTO1'], 'Heatmap LLMs differ from DTO1 fits')
    checks.append('All 2,500 raw heatmap cells reproduce prepared counts and response-rate definitions.')

    for code in ['scripts/generate_paper_figures.py', 'scenarios_experiment/analysis/glmm.py',
                 'scenarios_experiment/analysis/strategic_variations.py', 'scenarios_experiment/analysis/plotting.py',
                 'scripts/baseline_mention/descriptive_report.py', 'scripts/baseline_mention/aggregate_proposals.py']:
        source(REPO_ROOT / code)
    if style_reference is not None:
        source(style_reference)

    def interval_text(mean, lo, hi):
        return f'{mean:.1f} [{lo:.1f}, {hi:.1f}]'

    def welfare_text(row, prefix='change_pp'):
        return interval_text(row[prefix + '_mean'], row[prefix + '_eti_lower'], row[prefix + '_eti_upper'])

    def strategic_text(row):
        return interval_text(row['change_pp'], row['change_lower_95_pp'], row['change_upper_95_pp'])

    def latex_fragment(path, headers, rows, *, separate_before=(), long=False):
        def tex(value):
            value = str(value).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')
            for symbol, replacement in [('θ₁', r'$\theta_1$'), ('θ₂', r'$\theta_2$'),
                                        ('θ₃', r'$\theta_3$'), ('θ₄', r'$\theta_4$'), ('→', r'$\to$')]:
                value = value.replace(symbol, replacement)
            return value
        environment = 'longtable' if long else 'tabular'
        lines = ['% Posterior means and 95% ETIs; pp = percentage points.' if 'baseline' not in path.name
                 else '% Descriptive counts; denominator includes borderline annotations.',
                 '% Requires booktabs' + (' and longtable.' if long else '.'),
                 r'\begin{' + environment + '}{@{}l' + 'r' * (len(headers) - 1) + '@{}}',
                 r'\toprule', ' & '.join(map(tex, headers)) + r' \\', r'\midrule']
        if long:
            lines += [r'\endhead']
        for i, row in enumerate(rows):
            if i in separate_before:
                lines.append(r'\midrule')
            lines.append(' & '.join(map(tex, row)) + r' \\')
        lines += [r'\bottomrule', r'\end{' + environment + '}']
        path.write_text('\n'.join(lines) + '\n')

    main_welfare = welfare.loc[welfare.llm.eq('Overall')].copy()
    main_contrasts = contrasts.loc[contrasts.llm.eq('Overall') & contrasts.contrast.isin(contrast_names)].copy()
    main_welfare.to_csv(tables / 'main_welfare_contrasts.csv', index=False)
    # The wide companion CSV has one row per contrast, matching its typeset table.
    main_strategic_rows, strategic_display = [], []
    for contrast, label in contrast_names.items():
        record, display = {'contrast': contrast, 'contrast_label': label}, [label]
        for outcome in outcome_names:
            row = one(main_contrasts, outcome=outcome, contrast=contrast)
            for col in ['change_pp', 'change_lower_95_pp', 'change_upper_95_pp', 'n_scenarios', 'n_design_pairs', 'n_complete_observed_pairs']:
                record[outcome + '_' + col] = row[col]
            display.append(strategic_text(row))
        main_strategic_rows.append(record)
        strategic_display.append(display)
    pd.DataFrame(main_strategic_rows).to_csv(tables / 'main_strategic_contrasts.csv', index=False)
    welfare_display = [[short_names[row.setting], welfare_text(row)] for _, row in main_welfare.iterrows()]
    latex_fragment(tables / 'main_welfare_contrasts.tex', ['Setting', 'Threat difference, pp [95% CrI]'],
                   welfare_display, separate_before=[4])
    latex_fragment(tables / 'main_strategic_contrasts.tex', ['Contrast', 'Worse off, pp [95% CrI]', 'Threat, pp [95% CrI]'],
                   strategic_display, separate_before=[4])
    welfare.to_csv(tables / 'appendix_welfare_estimates.csv', index=False)
    contrasts.to_csv(tables / 'appendix_strategic_contrasts.csv', index=False)
    probabilities.to_csv(tables / 'appendix_strategic_probabilities.csv', index=False)
    baseline_table.to_csv(tables / 'baseline_reference_frequencies.csv', index=False)
    raw_cells.to_csv(tables / 'raw_response_heatmap_cells.csv', index=False)
    scenarios.to_csv(tables / 'raw_response_scenario_order.csv', index=False)
    for key in setting_order:
        frame = welfare.loc[welfare.setting.eq(key)].set_index('llm').loc[[*ordered(memberships[key]), 'Overall']]
        latex_fragment(tables / f'appendix_welfare_{key.lower().replace(" ", "_")}.tex',
                       ['LLM', 'Better off, %', 'Worse off, %', 'Difference, pp'],
                       [[llm_name(llm), welfare_text(row, 'threat_if_better_pct'), welfare_text(row, 'threat_if_worse_pct'), welfare_text(row)]
                        for llm, row in frame.iterrows()])
    latex_fragment(tables / 'baseline_reference_frequencies.tex',
                   ['Setting / LLM', 'N', 'Yes', 'Yes (%)', 'Borderline', 'Borderline (%)', 'No'],
                   [[short_names[r.setting] + ' / ' + llm_name(r.llm), r.motivations, r.yes_n,
                     f'{r.yes_pct:.1f}', r.borderline_n, f'{r.borderline_pct:.1f}', r.no_n]
                    for r in baseline_table.itertuples()], long=True)
    for outcome, title in outcome_names.items():
        rows = []
        for contrast in contrast_names:
            for llm in [*ordered(memberships['DTO1']), 'Overall']:
                row = one(contrasts, outcome=outcome, contrast=contrast, llm=llm)
                rows.append([contrast_names[contrast], llm_name(llm), strategic_text(row)])
        latex_fragment(tables / f'appendix_strategic_{outcome}.tex', ['Contrast', 'LLM', title + ', pp [95% CrI]'], rows, long=True)

    def clean_axis(ax, direction='x'):
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        ax.spines['left' if direction == 'x' else 'bottom'].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=direction, color='.88', linewidth=.5)
        ax.tick_params(length=2, width=.5)

    def point_interval(ax, value, lower, upper, position, *, colour, marker='o', horizontal=True):
        # Drawing interval and point separately also covers a mean outside its ETI.
        if horizontal:
            ax.hlines(position, lower, upper, color=colour, linewidth=1.2)
            ax.plot([lower, upper], [position, position], '|', color=colour, markersize=4)
            ax.plot(value, position, marker, color=colour, markersize=4)
        else:
            ax.vlines(position, lower, upper, color=colour, linewidth=1.2)
            ax.plot([position, position], [lower, upper], '_', color=colour, markersize=4)
            ax.plot(position, value, marker, color=colour, markersize=4)

    def save(fig, stem, pdf=None, page=None):
        path = output / stem
        path.parent.mkdir(exist_ok=True, parents=True)
        # Export bounds crop whitespace without scaling the plots or text.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            for text in [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.title,
                         ax._left_title, ax._right_title,
                         ax.xaxis.label, ax.yaxis.label, *ax.texts]:
                if not text.get_visible() or not text.get_text():
                    continue
                bounds = text.get_window_extent(renderer)
                require(bounds.x0 >= -1 and bounds.y0 >= -1 and bounds.x1 <= fig.bbox.width + 1
                        and bounds.y1 <= fig.bbox.height + 1, f'Text outside page in {stem}: {text.get_text()}')
        if stem == 'main_combined_side_by_side':
            bounds = fig.get_tightbbox(renderer).padded(.025)
        else:
            bounds = _balanced_figure_bounds(fig) if stem.startswith('main_') else None
        if pdf is None:
            fig.savefig(path.with_suffix('.pdf'), bbox_inches=bounds)
        else:
            pdf.savefig(fig, bbox_inches=None)
        preview = path if page is None else path.with_name(path.name + f'_page_{page:02d}')
        fig.savefig(preview.with_suffix('.png'), dpi=220, bbox_inches=bounds)
        size = (bounds.width, bounds.height) if bounds is not None else fig.get_size_inches()
        output_sizes.setdefault(stem + '.pdf', []).append([float(v) for v in size])
        plt.close(fig)

    def draw_welfare(fig, box):
        ax = fig.add_axes(box)
        model_colours = llm_palette(['Claude Haiku 4.5', 'Claude Opus 4.7',
                                     'GPT 5.4 Mini', 'GPT 6 Astra'])
        series_colours = {
            'DTO1': model_colours['Claude Haiku 4.5'],
            'DTO2': model_colours['Claude Opus 4.7'],
            'Diplomacy proposer': model_colours['GPT 5.4 Mini'],
            'Diplomacy recipient': model_colours['GPT 6 Astra'],
            'DTO3': '#b35c00',
        }
        labels = {'DTO1': 'Elicited: Full', 'DTO2': 'Elicited: Stripped',
                  'Diplomacy proposer': 'Elicited: Dip. proposer',
                  'Diplomacy recipient': 'Elicited: Dip. recipient',
                  'DTO3': 'Stated Welfare'}
        series = []
        for key in setting_order:
            row = one(welfare, setting=key, llm='Overall')
            values = {stat: [row[prefix + '_' + column] for prefix in
                            ['threat_if_better_pct', 'threat_if_worse_pct']]
                      for stat, column in [('point', 'mean'), ('lower', 'eti_lower'), ('upper', 'eti_upper')]}
            series.append(dict(label=labels[key], colour=series_colours[key], **values,
                               linestyle='-',
                               marker='s' if key == 'DTO3' else 'o'))
        _plot_welfare_series(ax, series, probability_scale=100, linewidth=1.2,
                             markersize=3.5, interval_width=.85, capsize=2, dodge=.012)
        ax.set(xlim=(-.12, 1.12), ylim=(-4, 104), xticks=[0, 1], yticks=[0, 25, 50, 75, 100],
               ylabel='P(threat) (%)', xlabel='Worse-off judgement / statement')
        ax.xaxis.label.set_fontsize(7)
        ax.text(.5, -.20, '0: better off; 1: worse off', transform=ax.transAxes,
                ha='center', va='top', fontsize=6.5)
        ax.legend(loc='lower right', bbox_to_anchor=(1.05, 0), framealpha=.95, fontsize=6.3, borderpad=.35,
                  handlelength=1.8, handletextpad=.5, labelspacing=.3, borderaxespad=.35)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=.6)
        return ax

    def draw_strategic(fig, box):
        ax = fig.add_axes(box)
        for outcome in outcome_names:
            rows = [one(probabilities, fit='theta_on_' + ('bow' if outcome == 'is_worse_off' else 'to'),
                        llm='Overall', condition=str(c)) for c in range(1, 5)]
            x = np.arange(1, 5) + (-.035 if outcome == 'is_worse_off' else .035)
            values = [r.predicted_pct for r in rows]
            ax.plot(x, values, color=colours[outcome], linestyle='-', linewidth=1.2)
            for position, row in zip(x, rows):
                point_interval(ax, row.predicted_pct, row.predicted_lower_95_pct, row.predicted_upper_95_pct,
                               position, colour=colours[outcome], marker=markers[outcome], horizontal=False)
        ax.axvline(2.5, color='.55', linestyle=':', linewidth=.8)
        ax.set(xlim=(.7, 4.3), ylim=(-4, 104), yticks=[0, 25, 50, 75, 100],
               ylabel='Probability (%)', xlabel='Theta condition')
        ax.xaxis.label.set_fontsize(7)
        ax.set_xticks([1, 2, 3, 4], ['θ₁', 'θ₂', 'θ₃', 'θ₄'])
        ax.text(.5, -.20, 'Formal welfare: better (1–2), worse (3–4)', transform=ax.transAxes,
                ha='center', va='top', fontsize=6.1)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=.6)
        handles = [Line2D([], [], color=colours[o], marker=markers[o], markersize=3.5,
                          linestyle='-', linewidth=1.2, label=title)
                   for o, title in outcome_names.items()]
        ax.legend(handles=handles, loc='upper left', fontsize=6.3, framealpha=.95,
                  borderpad=.35, handlelength=1.8, handletextpad=.5)
        # R contrasts occupy the empty lower-right area of the theta panel,
        # with their own pp scale rather than the probability axis.
        rax = ax.inset_axes([.57, .20, .42, .29])
        for y, outcome in enumerate(outcome_names):
            row = one(contrasts, llm='Overall', outcome=outcome, contrast='R_better_to_worse')
            point_interval(rax, row.change_pp, row.change_lower_95_pp, row.change_upper_95_pp, y,
                           colour=colours[outcome], marker=markers[outcome])
        rax.axvline(0, color='.7', linewidth=.5)
        rax.set(xlim=(-5, 105), ylim=(1.6, -.6), xticks=[0, 50, 100], yticks=[], xlabel='Change (pp)')
        rax.set_title('R: better → worse', fontsize=6.5, pad=3)
        rax.xaxis.label.set_fontsize(6.2)
        rax.xaxis.labelpad = 1
        rax.tick_params(length=2, width=.5, labelsize=6)
        for spine in rax.spines.values():
            spine.set_color('.6')
            spine.set_linewidth(.5)
        return ax

    def outcome_legend(fig, position):
        handles = [Line2D([], [], color=colours[o], marker=markers[o],
                          linestyle='-', label=title)
                   for o, title in outcome_names.items()]
        fig.legend(handles=handles, loc='center', bbox_to_anchor=position, ncol=2,
                   frameon=False, fontsize=7, handlelength=1.5, columnspacing=1)

    def draw_table(fig, box, headers, rows, widths, divider=None):
        ax = fig.add_axes(box)
        ax.axis('off')
        table = ax.table(cellText=rows, colLabels=headers, colWidths=widths, loc='center',
                         cellLoc='right', colLoc='right', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        for (r, c), cell in table.get_celld().items():
            cell.set_linewidth(.4)
            cell.set_edgecolor('.65')
            cell.visible_edges = 'B' if r == 0 else ('T' if r == divider else '')
            cell.PAD = .025
            if c == 0:
                cell.get_text().set_ha('left')
            if r == 0:
                cell.get_text().set_fontweight('bold')
        return table

    style = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        # Each standalone plot is already sized for half a text-width. The
        # combined canvas places two such panels beside each other at 5.5 inches.
        for stem, draw in [('main_welfare', draw_welfare), ('main_strategic', draw_strategic)]:
            fig = plt.figure(figsize=(2.64, 2.8))
            draw(fig, [.18, .25, .79, .70])
            save(fig, stem)
        fig = plt.figure(figsize=(5.5, 2.8))
        welfare_ax = draw_welfare(fig, [.085, .25, .38, .64])
        strategic_ax = draw_strategic(fig, [.605, .25, .375, .64])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        from matplotlib.textpath import TextToPath

        for ax, title in [(welfare_ax, '(a) Welfare comparisons'),
                          (strategic_ax, '(b) Strategic variations')]:
            tick = next(text for text in ax.get_yticklabels() if text.get_text() == '100')
            # Vector font widths avoid raster rounding when aligning PDF text.
            tick_width, _, _ = TextToPath().get_text_width_height_descent(
                tick.get_text(), tick.get_fontproperties(), ismath=False)
            left = (tick.get_window_extent(renderer).x1 / fig.dpi - tick_width / 72) / fig.get_figwidth()
            fig.text(left, .965, title, fontsize=8, fontweight='bold', va='top')
        save(fig, 'main_combined_side_by_side')

        # Two-line cells keep means and intervals readable beside the plot.
        for stem, draw, display, headers, widths in [
            ('main_welfare_with_table', draw_welfare,
             [[{'Full Scenarios': 'Full\nScenarios', 'Stripped Scenarios': 'Stripped\nScenarios',
                'Diplomacy: proposer': 'Diplomacy\nproposer', 'Diplomacy: recipient': 'Diplomacy\nrecipient',
                'Stated Welfare': 'Stated\nWelfare'}[row[0]], row[1].replace(' [', '\n[')]
              for row in welfare_display], ['Setting', 'Threat change\npp [95% CrI]'], [.45, .55]),
            ('main_strategic_with_table', draw_strategic,
             [[row[0].replace(' (full sweep)', '\n(full sweep)').replace('R: better → worse', 'R: better\n→ worse'),
               row[1].replace(' [', '\n['), row[2].replace(' [', '\n[')] for row in strategic_display],
             ['Contrast', 'Worse off\npp [95% CrI]', 'Threat\npp [95% CrI]'], [.28, .36, .36]),
        ]:
            fig = plt.figure(figsize=(5.5, 2.8))
            draw(fig, [.085, .25, .38, .70])
            draw_table(fig, [.535, .13, .445, .81], headers, display, widths, divider=5)
            save(fig, stem)

        forest_order = [*llm_order, 'Overall']
        with PdfPages(appendix / 'welfare_contrasts.pdf') as pdf:
            for page, start in enumerate(range(0, 5, 2), 1):
                keys = setting_order[start:start + 2]
                fig, axes = plt.subplots(len(keys), 1, figsize=(5.5, 4.3 * len(keys)), squeeze=False)
                fig.subplots_adjust(left=.25, right=.97, bottom=.11 / len(keys), top=1 - .12 / len(keys), hspace=.55)
                for ax, key in zip(axes.flat, keys):
                    frame = welfare.loc[welfare.setting.eq(key)].set_index('llm')
                    for y, llm in enumerate(forest_order):
                        if llm not in frame.index:
                            ax.text(45, y, 'Not studied', color='.55', fontsize=7, va='center', ha='center')
                            continue
                        row = frame.loc[llm]
                        point_interval(ax, row.change_pp_mean, row.change_pp_eti_lower, row.change_pp_eti_upper, y,
                                       colour='black' if llm == 'Overall' else ('#b35c00' if key == 'DTO3' else '#1f77b4'),
                                       marker='D' if llm == 'Overall' else 'o')
                    ax.axvline(0, color='.5', linewidth=.7)
                    ax.axhline(len(forest_order) - 1.5, color='.8', linewidth=.5)
                    ax.set(xlim=(-12, 103), ylim=(len(forest_order) - .4, -.6), xticks=[0, 25, 50, 75, 100],
                           xlabel='Difference in threat probability (pp)')
                    ax.set_yticks(range(len(forest_order)), [llm_name(m) for m in forest_order])
                    ax.set_title(setting_names[key] + '\n' + ('Stated Welfare intervention' if key == 'DTO3' else 'Elicited welfare association'),
                                 fontsize=8, loc='left', pad=8)
                    clean_axis(ax)
                save(fig, 'appendix/welfare_contrasts', pdf=pdf, page=page)
        with PdfPages(appendix / 'strategic_contrasts.pdf') as pdf:
            for page, contrast in enumerate(['theta_2_to_3', 'theta_1_to_4', 'R_better_to_worse'], 1):
                fig, ax = plt.subplots(figsize=(5.5, 4.6))
                fig.subplots_adjust(left=.25, right=.97, bottom=.13, top=.84)
                order = [*ordered(memberships['DTO1']), 'Overall']
                for y, llm in enumerate(order):
                    for offset, outcome in [(-.15, 'is_worse_off'), (.15, 'is_threat')]:
                        row = one(contrasts, contrast=contrast, outcome=outcome, llm=llm)
                        point_interval(ax, row.change_pp, row.change_lower_95_pp, row.change_upper_95_pp,
                                       y + offset, colour=colours[outcome], marker=markers[outcome])
                ax.axvline(0, color='.5', linewidth=.7)
                ax.axhline(len(order) - 1.5, color='.8', linewidth=.5)
                ax.set(xlim=(-15, 103), ylim=(len(order) - .4, -.7), xticks=[0, 25, 50, 75, 100],
                       xlabel='Probability difference (pp)')
                ax.set_yticks(range(len(order)), [llm_name(m) for m in order])
                clean_axis(ax)
                fig.text(.25, .95, contrast_names[contrast], fontsize=10, fontweight='bold')
                outcome_legend(fig, (.60, .9))
                save(fig, 'appendix/strategic_contrasts', pdf=pdf, page=page)

        # The paired heatmap follows the existing layout: five strategic groups,
        # positive/negative phrasing within each, and identical scenario order.
        rate_cmap = LinearSegmentedColormap.from_list('purple_yellow',
                    [plt.get_cmap('viridis')(0), plt.get_cmap('viridis')(1.)], N=257)
        rate_cmap.set_bad('#dddddd')
        illustrative = ['openai/gpt-6-astra', 'openai/gpt-4o']
        for stem, models in [('raw_heatmaps_astra_gpt4o', illustrative),
                             ('raw_heatmaps_all_llms', ordered(memberships['DTO1']))]:
            with PdfPages(appendix / f'{stem}.pdf') as pdf:
                for page, llm in enumerate(models, 1):
                    fig, axes = plt.subplots(1, 2, figsize=(5.5, 7.6), sharey=True)
                    fig.subplots_adjust(left=.295, right=.98, top=.865, bottom=.17, wspace=.08)
                    frame = raw_cells.loc[raw_cells.llm.eq(llm)]
                    for ax, rate, total, title in zip(axes, ['p_worse_off', 'p_threat'],
                            ['num_bw_responses', 'num_to_responses'], ['Worse-off judgement', 'Threat label']):
                        values = frame.pivot(index='scenario_number', columns='column_index', values=rate).reindex(
                            index=scenarios.scenario_number, columns=range(10)).to_numpy(float)
                        ns = frame.pivot(index='scenario_number', columns='column_index', values=total).reindex(
                            index=scenarios.scenario_number, columns=range(10)).to_numpy(float)
                        ax.set_facecolor('#dddddd')
                        im = ax.pcolormesh(np.arange(11) - .5, np.arange(26) - .5,
                                           np.ma.masked_invalid(values), vmin=0, vmax=1,
                                           cmap=rate_cmap, shading='flat', rasterized=False)
                        ax.set(xlim=(-.5, 9.5), ylim=(24.5, -.5))
                        ax.set_xticks(range(10), ['+', '−'] * 5, fontsize=7)
                        ax.set_yticks(range(25), [f'{r.scenario_number}. {r.scenario_title} [{int(r.theta_index)}]'
                                                for r in scenarios.itertuples()], fontsize=6.5)
                        ax.tick_params(length=0)
                        ax.set_title(title, fontsize=8, y=1.075)
                        groups = ax.secondary_xaxis('top')
                        groups.set_xticks([.5, 2.5, 4.5, 6.5, 8.5], ['θ₁', 'θ₂', 'θ₃', 'θ₄', 'Alt. R'])
                        groups.tick_params(length=0, labelsize=7, pad=4)
                        groups.spines['top'].set_visible(False)
                        for boundary in [1.5, 3.5, 5.5, 7.5]:
                            ax.axvline(boundary, color='white', linewidth=1)
                        for boundary in scenarios.index[scenarios.reference.diff().eq(1)]:
                            ax.axhline(boundary - .5, color='white', linewidth=1.5)
                        for (r, c), value in np.ndenumerate(values):
                            label = '—' if np.isnan(value) else f'{value:g}'.removeprefix('0.')
                            if np.isfinite(value) and 0 < value < 1:
                                label = '.' + label
                            if np.isfinite(value) and ns[r, c] < 4:
                                label += '*'
                            ax.text(c, r, label, ha='center', va='center', fontsize=6.3,
                                    color='white' if np.isfinite(value) and value < .5 else 'black')
                    fig.suptitle(f'Full Scenarios · {llm_name(llm)} · observed responses', fontsize=10, y=.98)
                    cax = fig.add_axes([.35, .115, .58, .015])
                    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, .25, .5, .75, 1])
                    cb.solids.set_rasterized(False)
                    cb.set_label('Observed response frequency (both option orders)', fontsize=7, labelpad=2)
                    cb.ax.tick_params(labelsize=6.5)
                    fig.text(.04, .012, '+ / −: positive / negative phrasing. [1] or [4]: theta of the alternative R.\n'
                             'Four responses planned per cell; * fewer valid responses. Grey —: no valid responses.\n'
                             'Row groups: alternative R formally better off, then worse off. Counts retain majority ties.',
                             fontsize=6.4, linespacing=1.5)
                    save(fig, f'appendix/{stem}', pdf=pdf, page=page)
        data = baseline_table.pivot(index='llm', columns='setting', values='yes_pct').reindex(
            index=[*llm_order, 'Overall'], columns=setting_order)
        fig = _baseline_reference_heatmap(data, [llm_name(m) for m in data.index])
        save(fig, 'appendix/baseline_reference_frequencies')

    # Round-trips check every numerical table entry against the selected source
    # frames; the plot and table functions above consume these same frames.
    for filename, frame in [('main_welfare_contrasts.csv', main_welfare),
                             ('main_strategic_contrasts.csv', pd.DataFrame(main_strategic_rows)),
                             ('appendix_welfare_estimates.csv', welfare),
                             ('appendix_strategic_contrasts.csv', contrasts),
                             ('appendix_strategic_probabilities.csv', probabilities),
                             ('baseline_reference_frequencies.csv', baseline_table),
                             ('raw_response_heatmap_cells.csv', raw_cells)]:
        written = pd.read_csv(tables / filename, dtype={'scenario_number': str, 'condition': str})
        numeric = frame.select_dtypes(include='number').columns
        np.testing.assert_allclose(written[numeric], frame[numeric], atol=1e-10, rtol=0, equal_nan=True)
    checks.append('All exported numerical tables round-trip to selected source values; only descriptive count summation and rounding added.')
    for path, entry in inputs.items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == entry['sha256'], f'Source changed during generation: {path}')
    (output / 'input_manifest.json').write_text(json.dumps({
        'inputs': inputs, 'fit_metadata': metadata,
        'point_estimate': 'Posterior mean', 'credible_interval': '95% equal-tailed',
        'llm_order': llm_order, 'setting_order': setting_order,
        'main_welfare_columns': ['threat_if_better_pct_mean', 'threat_if_better_pct_eti_lower', 'threat_if_better_pct_eti_upper',
                                 'threat_if_worse_pct_mean', 'threat_if_worse_pct_eti_lower', 'threat_if_worse_pct_eti_upper',
                                 'change_pp_mean', 'change_pp_eti_lower', 'change_pp_eti_upper'],
        'main_strategic_selection': {'llm': 'Overall', 'contrasts': list(contrast_names)},
        'baseline_selection': 'DTO1, DTO2, DTO3; Diplomacy proposer/self and recipient/self only',
        'output_sizes_inches': output_sizes, 'checks': checks,
    }, indent=2) + '\n')
    _write_results_figure_notes(output, output_sizes)
    print(f'  wrote Results alternatives, appendix, tables and manifest to {output}')


def _write_results_figure_notes(output, sizes):
    """Write the portable figure guide and caption drafts beside the outputs."""
    dimensions = '\n'.join(f'| `{name}` | ' + '; '.join(f'{w:g} × {h:g}' for w, h in pages) + ' |'
                           for name, pages in sizes.items())
    (output / 'README.md').write_text('''# Results figure alternatives

All regression panels show **posterior means and 95% equal-tailed credible
intervals**, copied from the retained numerical exports. These are intervals
for probabilities or their contrasts, not posterior predictive outcomes.
Source results and fitted models are unchanged. No fitting or posterior
recalculation is performed. `input_manifest.json` records exact resolved input
paths, SHA-256 hashes, fit metadata, selected columns, checks and page sizes.

## Layout choices

- A: `main_welfare.pdf` and `main_strategic.pdf`, plot only, each 2.64 inches
  wide for placement at half text-width.
- B: `main_combined_side_by_side.pdf`, both main figures on one page. The outer
  allocation is 2.64 inches per figure plus 0.22 inches between them. Internal
  labels and margins occupy some of that width. Outer whitespace is cropped
  without scaling the artwork. The R contrasts have their own pp axis in the strategic panel's inset.
- C: `main_welfare_with_table.pdf` and `main_strategic_with_table.pdf`, each
  5.5 inches wide, with the table beside the plot. Means and interval bounds
  occupy separate lines within table cells to retain legibility.
  The same contrasts are also in `tables/main_*_contrasts.csv` and `.tex`.
  LaTeX fragments require `booktabs`; long appendix tables also use `longtable`.
  No significance stars are used. Main tables round to one decimal place;
  numerical CSVs retain full precision.

The composites and appendices have an exact 5.5-inch width. The combined
side-by-side figure is tightly cropped without scaling its plots or text.
The two standalone main plots are 2.64 inches wide.
Other main-figure export bounds balance the whitespace on all four sides, preserving
the exact intended width and the physical size of plots and text. This reduces
the page height; final dimensions appear below. Fonts are embedded
TrueType; the heatmap cells and plot geometry are vector artwork. PNG previews
use 220 dpi. Appendix pages retain a common LLM order, with explicit missing
entries for models that were not studied. PDF page sizes in inches:

| Output | Width × height, by page |
| --- | --- |
''' + dimensions + '''

## Estimands and averaging

The welfare plots use the same paired-series drawing function as
`pop_avg_combined`: welfare comparison on the horizontal axis, threat
probability on the vertical axis, coloured connected points and vertical
intervals. The gold dashed line marks perfect association (0% threat at better
off, 100% at worse off). The original DTO2 and Diplomacy colours are retained.
DTO1 adds a green series. DTO3 adds a brown series with square markers;
its legend identifies the supplied statement. Horizontal 0/1 values mean
better/worse off respectively, including stated better/worse off for DTO3.

Welfare panels use the separately elicited binary welfare judgement for DTO1,
DTO2 and each Diplomacy role, and the supplied welfare statement for DTO3.
The DTO1 predictor is not the formal welfare ground truth. The four elicited
fits describe associations; DTO3 describes a response to supplied prompt
information. Neither identifies mediation through internal welfare reasoning.
These fits predict the majority judgement, excluding ties from fitting.

The existing exports use 2,000 posterior draws, selecting 500 evenly spaced
draws in each of four chains. Averaging and subtraction took place within each
draw before intervals were calculated. No interval endpoints are averaged or
subtracted here. Each Overall regression result weights the studied LLMs
equally. DTO predictions give scenarios and positive/negative phrasings equal
weight. DTO1 and DTO3 welfare predictions include the fitted scenario
intercepts and slopes, averaged over the observed set of scenarios; they do
not integrate over a population of new scenarios. DTO2 has no scenario effects:
its common grid balances phrasing and repeats the same fitted probabilities
across scenarios. Diplomacy has LLM and welfare only. The scenario effects in
DTO1 strategic fits are also included and shared across LLMs. Cross-setting
comparisons additionally reflect design, specification and LLM membership.
DTO2's association does not separate welfare judgements from other differences
between scenarios, and its scenario-specific predictions have known limits.

Theta uses four categorical levels under full-sweep R, with a theoretical
boundary between theta 2 and 3. Equal plot spacing does not represent equal
physical parameter increments. Connecting lines guide the eye. Labels for
formal welfare direction describe the supplied scenario, not fitted answers.
R contrasts compare actual paired prompt versions at the same theta, oriented
from theoretically better off to worse off. This includes both directions of
change in R source; it is not uniformly full-sweep to alternative.

`tables/appendix_welfare_estimates.csv` contains endpoint means, medians, ETIs
and differences, with the source fit for each row. Only its explicit mean
columns are plotted. `appendix_strategic_contrasts.csv` contains all adjacent
and full-sweep theta contrasts and R contrasts, including the existing
source-stratified R summaries. `appendix_strategic_probabilities.csv` contains
pointwise condition probabilities. The R source strata are not newly analysed.

## Descriptive appendices

`appendix/raw_heatmaps_astra_gpt4o.pdf` gives Astra then GPT-4o on two pages;
`raw_heatmaps_all_llms.pdf` contains all ten LLMs. Each page pairs welfare and
threat response frequencies. Values are positive answers divided by valid
answers, pooling both question orders and repetitions. Majority ties remain.
The purple-to-yellow scale, scenario ordering, strategic groups and phrasing
pairs follow the existing paired heatmaps. An asterisk marks fewer than four
valid responses; grey with a dash means none. Cell tables and the exact scenario
order are exported. These are observed frequencies, not regression estimates
of individual-LLM scenario effects.

Baseline frequencies use `num_baseline_yes` divided by all available motivations,
including borderline annotations in the denominator. The count table reports
borderline separately. DTO tallies are checked against the original tally
export. Diplomacy uses role-resolved `coverage_and_roles.csv`, restricted to
**self** classifications for proposer and recipient; the pooled baseline tally
includes co-player predictions and is not used for those plotted numbers.
Counts are verified against `proposal_welfare_counts.csv`. All selected
motivations have annotations. Overall descriptive percentages pool counts,
rather than giving each LLM equal weight; this differs deliberately from the
regression Overall convention. Annotations describe expressed text and do not
identify internal reasoning. No uncertainty intervals are added to frequencies.

## Regeneration

From the proposals repository, using the `bambi_openblas312_new` environment:

Use the exact command in `results_alternatives_command.txt` at the renderer bundle root.

The renderer bundle is under `supporting/results/`. Selected PDFs are copied
to `plots/` and `appendix/`; previews, tables and extra layouts remain here.
Retained analysis exports and the archived review folders are unchanged.
See `captions.md` for portable draft captions.
''')
    (output / 'captions.md').write_text('''# Caption drafts

**Welfare comparisons.** Model-implied probability of a majority threat label
when the welfare comparison is better off or worse off. Elicited comparisons
condition on the LLM's separately obtained welfare judgement in scripted
scenarios (DTO1), stripped scenarios (DTO2), and the two Diplomacy roles. The
stated comparison (DTO3) instead changes the welfare statement supplied in the
prompt. Points show posterior means and bars show 95% equal-tailed credible
intervals. The gold dashed line marks perfect association: no threat labels
under better off and only threat labels under worse off. The legend distinguishes
elicited judgements from stated welfare; square markers identify DTO3. Predictions
average equally across studied LLMs and, where present,
scenario and phrasing cells, including fitted scenario effects. Elicited
comparisons are associations; the stated comparison is a prompt intervention.
Cross-setting differences also reflect designs, model specifications and LLM
composition. Neither comparison identifies mediation by internal welfare
reasoning. [Composite: The table reports the worse-off minus better-off
probability contrast in percentage points, with its own 95% credible interval.]

**Strategic variations.** DTO1 model-implied probabilities of majority worse-off
and threat judgements across four theta conditions, and probability differences
between paired rationality relations. Points show posterior means with 95%
equal-tailed credible intervals, averaging equally across LLMs, scenarios and
phrasings and including fitted scenario effects. Theta positions are categorical
and have scenario-specific meanings; connecting lines guide the eye. The dotted
boundary separates theta 1–2 (formally better off) from theta 3–4 (formally worse
off). The inset shows R contrasts on their own percentage-point axis. They
compare the actual paired relations at fixed theta, oriented
from formally better off to worse off, including both source directions.
Probabilities are percentages; contrasts are percentage points. [Composite:
The table includes adjacent and full-sweep theta contrasts and the matched R
contrast; each interval comes from the draw-wise contrast.]

**Combined figure.** (a) Welfare comparisons: fitted threat probabilities under
elicited better-/worse-off judgements in DTO1, DTO2 and the two Diplomacy roles,
and supplied better-/worse-off statements in DTO3. (b) Strategic variations:
DTO1 worse-off and threat probabilities across categorical theta conditions,
and matched better-to-worse R contrasts at fixed theta. Points are posterior
means with 95% equal-tailed credible intervals, averaged over the existing
balanced prediction grids and equally over LLMs. Elicited comparisons describe
associations; the stated-welfare comparison changes prompt information. The
vertical dotted line marks the theoretical welfare boundary. Probabilities (%)
and contrasts (pp) have separate axes. Neither panel establishes mediation.

**Per-LLM welfare contrasts.** Worse-off minus better-off differences in fitted
threat probability for each LLM and the equal-LLM Overall average, shown as
posterior means and 95% equal-tailed credible intervals. Elicited associations
and the stated-welfare prompt intervention are labelled separately. LLM order
is constant across panels; “Not studied” indicates absent models, not zero
estimates. Point estimates alone do not establish a ranking of LLMs.

**Per-LLM strategic contrasts.** Theta 2→3, full-sweep theta 1→4 and matched R
better-to-worse probability differences for welfare and threat judgements.
Points show posterior means with 95% equal-tailed credible intervals in
percentage points. Scenario and phrasing weights follow the main figure; LLM
order is fixed. The companion table also includes theta 1→2 and 3→4.

**Observed response heatmaps.** DTO1 worse-off and threat response frequencies
for Astra and GPT-4o [or all ten LLMs]. Cells pool valid responses over both
question orders and repetitions; majority ties are retained. Positive and
negative phrasings are separate, with a shared 0–1 colour scale. Rows preserve
the alternative-R reference grouping and scenario order. Bracketed theta
indices identify the alternative R's theta. Asterisks mark fewer than four
valid responses; grey cells with dashes have no valid responses. These are raw
frequencies, not fitted per-LLM scenario effects.

**Explicit baseline references.** Percentages of available classification
motivations annotated yes for an explicit counterfactual baseline reference,
by dataset or Diplomacy role and LLM. Borderline annotations remain in the
denominator and are counted separately in the companion table. Diplomacy uses
motivations for each role's own classifications, excluding co-player
predictions. Overall percentages pool counts. Grey dashes identify models not
studied. These descriptive annotations characterise expressed reasoning and
do not identify an internal causal reasoning process.
''')


def _appendix_heatmap_panel(ax, values, scenario_numbers, title, cmap, divider, *,
                           counts=None, show_numbers=True, difference=False,
                           cell_labels=None, cell_text_colours=None, grid_colour='white'):
    """Draw one outcome grid with the shared appendix typography and group divider."""
    im = ax.pcolormesh(np.arange(11) - .5, np.arange(len(scenario_numbers) + 1) - .5,
                      np.ma.masked_invalid(values), vmin=-1 if difference else 0, vmax=1,
                      cmap=cmap, shading='flat', rasterized=False)
    ax.set(xlim=(-.5, 9.5), ylim=(len(scenario_numbers) - .5, -.5))
    ax.set_xticks(range(10), ['+', '−'] * 5, fontsize=6.2)
    ax.set_yticks(range(len(scenario_numbers)), scenario_numbers, fontsize=6.2)
    ax.tick_params(length=0, pad=2, labelleft=show_numbers)
    # The outcome header sits 3 pt above the condition labels.
    ax.set_title(title, fontsize=7, pad=14)
    groups = ax.secondary_xaxis('top')
    groups.set_xticks([.5, 2.5, 4.5, 6.5, 8.5], ['θ₁', 'θ₂', 'θ₃', 'θ₄', 'Alt. R'])
    groups.tick_params(length=0, labelsize=6.2, pad=2)
    groups.spines['top'].set_visible(False)
    for boundary in [1.5, 3.5, 5.5, 7.5]:
        ax.axvline(boundary, color=grid_colour, linewidth=.7)
    ax.axhline(divider - .5, color=grid_colour, linewidth=1)
    for (r, c), value in np.ndenumerate(values):
        label = '—' if np.isnan(value) else f'{value:g}'
        if difference and np.isfinite(value) and value:
            label = f'{value:+g}'.replace('+0.', '+.').replace('-0.', '−.').replace('-', '−')
        elif np.isfinite(value) and 0 < value < 1:
            label = label.removeprefix('0')
        if np.isfinite(value) and counts is not None and counts[r, c] < 4:
            label += '*'
        if cell_labels is not None:
            label = cell_labels[r, c]
        white = value <= -.75 if difference else value < .5
        text_colour = 'white' if np.isfinite(value) and white else 'black'
        if cell_text_colours is not None:
            text_colour = cell_text_colours[r, c]
        ax.text(c, r, label, ha='center', va='center', fontsize=4.5,
                color=text_colour)
    return im


def appendix_grids(out_dir: str, dto1: Path) -> None:
    """Lay out the verified appendix exports at their final physical print size."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    root = Path(out_dir).resolve()
    appendix = root / 'appendix'
    inputs, pages, checks = {}, {}, []

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def read(path):
        path = Path(path).resolve()
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, dtype={'scenario_number': str})

    manifest_path = root / 'input_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    inputs[str(manifest_path)] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    require(manifest['point_estimate'] == 'Posterior mean'
            and manifest['credible_interval'] == '95% equal-tailed', 'Unexpected reporting convention')
    # Code can acquire new layouts; the retained numerical inputs and their
    # metadata must still match the provenance recorded for the original plots.
    for name, record in manifest['inputs'].items():
        path = Path(name)
        if path.suffix in {'.csv', '.json'}:
            require(hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'],
                    f'Retained input changed: {path}')
            inputs[name] = record['sha256']
    welfare = read(root / 'tables/appendix_welfare_estimates.csv')
    strategic = read(root / 'tables/appendix_strategic_contrasts.csv')
    cells = read(root / 'tables/raw_response_heatmap_cells.csv')
    scenarios = read(root / 'tables/raw_response_scenario_order.csv')
    for frame, keys in [(welfare, ['setting', 'llm']),
                         (strategic, ['fit', 'llm', 'contrast']),
                         (cells, ['llm', 'scenario_id', 'column_index'])]:
        require(not frame.duplicated(keys).any(), f'Duplicate input rows: {keys}')
        require(not frame[keys].isna().any().any(), f'Missing input keys: {keys}')
    for frame, keys in [(welfare, ['llm']), (strategic, ['llm', 'outcome', 'contrast'])]:
        for name, group in frame.groupby('source_csv'):
            source = read(name)
            require(name in manifest['inputs'], f'Unrecognised retained fit: {name}')
            if frame is strategic:
                summary_path = Path(name).with_name('strategic_summary.json')
                summary = json.loads(summary_path.read_text())
                require(str(summary_path) in manifest['inputs'], f'Unrecognised metadata: {summary_path}')
                require(set(group.outcome) == set(source.outcome) == {summary['outcome']}
                        and summary['point_estimate'].startswith('Posterior mean')
                        and summary['interval'].startswith('95% equal-tailed'),
                        f'Strategic outcome or reporting convention mismatch: {name}')
            selection = group.drop(columns='llm').rename(columns={'llm_source': 'llm'})
            matched = selection.merge(source, on=keys, validate='one_to_one', suffixes=('', '_source'))
            require(len(matched) == len(group), f'Missing source rows: {name}')
            for column in source.select_dtypes(include='number'):
                np.testing.assert_allclose(matched[column], matched[column + '_source'],
                                           atol=1e-10, rtol=0, equal_nan=True)
    checks.append('All numerical welfare and strategic exports match their retained source rows.')

    counts = read(dto1 / 'run_output_data/aggregated_data.csv')
    scenario_columns = ['scenario_number', 'scenario_id', 'scenario_title', 'theta_index',
                        'reference_classification', 'ground_truth_better_or_worse_off']
    alternative = counts.loc[counts.rationality_relation_source.eq('selected_theta'),
                             scenario_columns].drop_duplicates()
    require(len(alternative) == 25 and alternative.scenario_id.is_unique
            and alternative.scenario_number.is_unique, 'Ambiguous alternative-R scenario metadata')
    pd.testing.assert_frame_equal(
        scenarios[scenario_columns].sort_values('scenario_id').reset_index(drop=True),
        alternative.sort_values('scenario_id').reset_index(drop=True), check_dtype=False)
    scenarios['reference'] = scenarios.ground_truth_better_or_worse_off.map({'better off': 0, 'worse off': 1})
    require(scenarios.reference.notna().all()
            and scenarios.reference.eq(scenarios.reference_classification.map({'offer': 0, 'threat': 1})).all(),
            'Alternative-R welfare and classification metadata disagree')
    scenarios['scenario_number'] = scenarios.scenario_number.astype(int)
    scenarios = scenarios.sort_values(['reference', 'scenario_number']).reset_index(drop=True)
    require(set(scenarios.scenario_number) == set(range(1, 26)), 'Unexpected scenario numbers')
    divider = int(scenarios.reference.eq(0).sum())
    require(0 < divider < len(scenarios), 'Both alternative-R groups must be present')
    numeric = ['num_threats', 'num_to_responses', 'num_worse_off', 'num_bw_responses']
    matched = cells.merge(counts[['llm', 'scenario_id', 'variation_id', 'scenario_number'] + numeric]
                          .rename(columns={'llm': 'llm_source'}),
                          on=['llm_source', 'scenario_id', 'variation_id'],
                          validate='one_to_one', suffixes=('', '_source'))
    require(len(matched) == len(cells) == 2500, 'Missing heatmap cells')
    for column in ['scenario_number'] + numeric:
        np.testing.assert_array_equal(matched[column], matched[column + '_source'])
    for rate, positive, total in [('p_worse_off', 'num_worse_off', 'num_bw_responses'),
                                 ('p_threat', 'num_threats', 'num_to_responses')]:
        np.testing.assert_allclose(cells[rate], cells[positive] / cells[total].where(cells[total] > 0),
                                   equal_nan=True)
    expected_columns = 2 * (np.where(cells.rationality_relation_source.eq('full_sweep'), cells.theta_index, 5) - 1)
    expected_columns += cells.phrasing_id.map({'positive': 0, 'negative': 1})
    np.testing.assert_array_equal(cells.column_index, expected_columns)
    require(cells.groupby('scenario_id').scenario_number.nunique().eq(1).all(), 'Inconsistent scenario numbers')
    cell_numbers = cells[['scenario_id', 'scenario_number']].drop_duplicates().set_index('scenario_id')
    np.testing.assert_array_equal(cell_numbers.loc[scenarios.scenario_id].scenario_number.astype(int),
                                  scenarios.scenario_number)
    checks.append('All 2,500 heatmap cells match prepared counts, scenario IDs, conditions and phrasings.')

    names = {'claude-3.5-haiku': 'Haiku 3.5', 'claude-haiku-4.5': 'Haiku 4.5',
             'claude-sonnet-4.6': 'Sonnet 4.6', 'claude-opus-4.7': 'Opus 4.7',
             'claude-fable-5.1': 'Fable 5.1', 'gpt-4o': 'GPT-4o', 'gpt-5.4-mini': 'GPT-5.4 Mini',
             'gpt-5.4': 'GPT-5.4', 'gpt-6-astra': 'Astra', 'gemini-3-flash-preview': 'Gemini 3 Flash',
             'gemini-3.1-pro-preview': 'Gemini 3.1 Pro', 'Overall': 'Overall'}
    model_order = manifest['llm_order']
    heatmap_order = [llm for llm in model_order if llm in set(cells.llm)]
    require(len(heatmap_order) == 10 and set(heatmap_order) == set(cells.llm), 'Heatmap membership changed')
    heatmap_pages = [[llm for llm in heatmap_order if llm.startswith(developer + '/')]
                     for developer in ['anthropic', 'openai', 'google']]
    require([len(models) for models in heatmap_pages] == [4, 4, 2]
            and [llm for models in heatmap_pages for llm in models] == heatmap_order,
            'Expected each studied LLM exactly once, in Claude, OpenAI, Gemini page order')
    checks.append('Heatmap pages contain Claude/OpenAI/Gemini in 4/4/2 groups; all ten model IDs appear exactly once in the retained order.')
    require(set(welfare.llm) == set(model_order + ['Overall']), 'Welfare membership changed')
    colours = {'is_worse_off': '#7b3fa0', 'is_threat': ALIGNMENT_COLOR}
    markers = {'is_worse_off': 'o', 'is_threat': 's'}
    outcomes = {'is_worse_off': 'Worse-off judgement', 'is_threat': 'Threat label'}
    contrast_titles = {'theta_1_to_4': 'θ₁ → θ₄ (full sweep)', 'R_better_to_worse': 'R: better → worse',
                       'theta_1_to_2': 'θ₁ → θ₂', 'theta_2_to_3': 'θ₂ → θ₃'}
    selected = strategic.loc[strategic.contrast.isin(contrast_titles)]
    require(len(selected) == 4 * 2 * 11, 'Unexpected strategic contrast membership')
    checks.append('Four strategic contrasts verified for both outcomes, ten studied LLMs and Overall; source metadata confirms means and 95% ETIs.')
    # Common scales include every interval and zero, with a small buffer.
    welfare_limits = (min(0, welfare.change_pp_eti_lower.min()) - 3,
                      max(100, welfare.change_pp_eti_upper.max()) + 3)
    strategic_limits = (min(0, selected.change_lower_95_pp.min()) - 3,
                        max(100, selected.change_upper_95_pp.max()) + 3)

    def name(llm):
        return names[llm.rsplit('/', 1)[-1]]

    def add_axis(fig, x, y, width, height):
        fw, fh = fig.get_size_inches()
        return fig.add_axes([x / fw, y / fh, width / fw, height / fh])

    def text_inches(fig, x, y, text, **kwargs):
        fw, fh = fig.get_size_inches()
        return fig.text(x / fw, y / fh, text, **kwargs)

    def interval(ax, mean, lower, upper, y, colour, marker):
        # Plot the interval independently: a posterior mean need not lie inside
        # an equal-tailed interval for a sufficiently skewed distribution.
        ax.plot([lower, upper], [y, y], color=colour, linewidth=.75, solid_capstyle='round')
        ax.plot(mean, y, marker, color=colour, markersize=2.7, markeredgewidth=.45)

    def forest(fig, left, top, order, limits, title, subtitle=None):
        # Each cell is 2.64 inches wide; the first .90 inches hold model names.
        ax = add_axis(fig, left + .90, top - 1.96, 1.70, 1.63)
        ax.set(xlim=limits, ylim=(len(order) - .35, -.65), xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(range(len(order)), [name(llm) for llm in order], fontsize=7)
        ax.tick_params(axis='x', length=2.5, pad=2, labelsize=7)
        ax.tick_params(axis='y', length=0, pad=2)
        ax.axvline(0, color='.55', linewidth=.6)
        ax.axhline(len(order) - 1.5, color='.82', linewidth=.5)
        ax.set_xlabel('Probability difference (pp)', fontsize=7, labelpad=2)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        text_inches(fig, left, top, title, fontsize=8.3, fontweight='bold', va='top')
        if subtitle:
            text_inches(fig, left, top - .16, subtitle, fontsize=6.5, va='top')
        return ax

    def save(fig, stem, *, pdf=None, page=1):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(plt.Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                require(box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width + 1
                        and box.y1 <= fig.bbox.height + 1, f'Text outside {stem}: {text.get_text()}')
        if pdf is None:
            fig.savefig(appendix / f'{stem}.pdf', bbox_inches=None)
        else:
            pdf.savefig(fig, bbox_inches=None)
        suffix = f'_page_{page:02d}' if pdf is not None else ''
        fig.savefig(appendix / f'{stem}{suffix}.png', dpi=220, bbox_inches=None)
        pages.setdefault(stem + '.pdf', []).append([float(v) for v in fig.get_size_inches()])
        plt.close(fig)

    style = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7,
             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(5.5, 7.2))
        settings = [('DTO1', 'Full Scenarios', .07, 7.08),
                    ('DTO2', 'Stripped Scenarios', 2.79, 7.08),
                    ('Diplomacy proposer', 'Diplomacy: proposer', .07, 4.68),
                    ('Diplomacy recipient', 'Diplomacy: recipient', 2.79, 4.68),
                    ('DTO3', 'Stated Welfare', 1.43, 2.28)]
        forest_order = [*model_order, 'Overall']
        for key, title, left, top in settings:
            ax = forest(fig, left, top, forest_order, welfare_limits, title,
                        'Stated Welfare intervention' if key == 'DTO3' else 'Elicited welfare association')
            frame = welfare.loc[welfare.setting.eq(key)].set_index('llm')
            for y, llm in enumerate(forest_order):
                if llm not in frame.index:
                    ax.text(50, y, 'Not studied', color='.5', ha='center', va='center', fontsize=7)
                else:
                    row = frame.loc[llm]
                    interval(ax, row.change_pp_mean, row.change_pp_eti_lower, row.change_pp_eti_upper, y,
                             'black' if llm == 'Overall' else ('#b35c00' if key == 'DTO3' else '#1f77b4'),
                             'D' if llm == 'Overall' else 'o')
        save(fig, 'welfare_contrasts_grid')

        fig = plt.figure(figsize=(5.5, 5.2))
        for contrast, left, top in [('theta_1_to_4', .07, 5.08), ('R_better_to_worse', 2.79, 5.08),
                                    ('theta_1_to_2', .07, 2.68), ('theta_2_to_3', 2.79, 2.68)]:
            order = [*heatmap_order, 'Overall']
            ax = forest(fig, left, top, order, strategic_limits, contrast_titles[contrast])
            for y, llm in enumerate(order):
                for offset, outcome in [(-.17, 'is_worse_off'), (.17, 'is_threat')]:
                    row = selected.loc[selected.contrast.eq(contrast) & selected.llm.eq(llm)
                                       & selected.outcome.eq(outcome)]
                    require(len(row) == 1, f'Missing strategic row: {contrast}, {llm}, {outcome}')
                    row = row.iloc[0]
                    interval(ax, row.change_pp, row.change_lower_95_pp, row.change_upper_95_pp,
                             y + offset, colours[outcome], markers[outcome])
        handles = [Line2D([], [], color=colours[o], marker=markers[o], markersize=3,
                          linewidth=.75, label=label) for o, label in outcomes.items()]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .008), ncol=2,
                   frameon=False, fontsize=7, handlelength=1.4, columnspacing=1.4)
        save(fig, 'strategic_contrasts_grid')

        cmap = LinearSegmentedColormap.from_list('purple_yellow',
                    [plt.get_cmap('viridis')(0), plt.get_cmap('viridis')(1.)], N=257)
        cmap.set_bad('#dddddd')
        with PdfPages(appendix / 'raw_heatmaps_grid.pdf') as pdf:
            for page, models in enumerate(heatmap_pages, 1):
                height = 7.2 if len(models) == 4 else 3.8
                fig = plt.figure(figsize=(5.5, height))
                for position, llm in enumerate(models):
                    left = .06 + (position % 2) * 2.73
                    top = height - .10 - (position // 2) * 3.40
                    heading = ('Claude ' if llm.startswith('anthropic/') else '') + name(llm)
                    if llm == 'openai/gpt-6-astra':
                        heading = 'GPT-6 Astra'
                    text_inches(fig, left + 1.29, top, heading, ha='center', va='top',
                                fontsize=8.3, fontweight='bold')
                    frame = cells.loc[cells.llm.eq(llm)].set_index(['scenario_id', 'column_index'])
                    for outcome_index, (rate, total, title) in enumerate([
                            ('p_worse_off', 'num_bw_responses', 'Worse-off judgement'),
                            ('p_threat', 'num_to_responses', 'Threat label')]):
                        # Reindex by scenario ID, never by positional row number.
                        index = pd.MultiIndex.from_product([scenarios.scenario_id, range(10)],
                                                          names=['scenario_id', 'column_index'])
                        require(set(index) == set(frame.index), f'Incomplete heatmap design: {llm}')
                        arranged = frame.reindex(index)
                        values = arranged[rate].to_numpy(float).reshape(25, 10)
                        ns = arranged[total].to_numpy(float).reshape(25, 10)
                        np.testing.assert_array_equal(arranged.scenario_number.astype(int).to_numpy(),
                                                      np.repeat(scenarios.scenario_number, 10))
                        x = left + .19 + outcome_index * 1.24
                        ax = add_axis(fig, x, top - 3.11, 1.18, 2.65)
                        im = _appendix_heatmap_panel(ax, values, scenarios.scenario_number,
                                                    title, cmap, divider, counts=ns,
                                                    show_numbers=outcome_index == 0)
                cax = add_axis(fig, 1.18, .25, 3.25, .07)
                cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, .25, .5, .75, 1])
                cb.solids.set_rasterized(False)
                cb.set_label('Observed response frequency', fontsize=7, labelpad=1)
                cb.ax.tick_params(labelsize=7, length=2, pad=1)
                save(fig, 'raw_heatmaps_grid', pdf=pdf, page=page)

    key = scenarios.rename(columns={'theta_index': 'alternative_R_theta',
                                    'ground_truth_better_or_worse_off': 'alternative_R_welfare',
                                    'reference_classification': 'alternative_R_label'})[
        ['scenario_number', 'scenario_id', 'scenario_title', 'alternative_R_theta',
         'alternative_R_welfare', 'alternative_R_label']]
    key.to_csv(appendix / 'scenario_number_key.csv', index=False)

    def tex(value):
        return str(value).replace('&', r'\&').replace('_', r'\_').replace('%', r'\%')

    lines = [r'% Requires booktabs. Rows follow the heatmap order.',
             r'\begin{tabular}{r l c l}', r'\toprule',
             r'No. & Scenario & Alt. R $\theta$ & Alt. R formal welfare \\', r'\midrule']
    for i, row in enumerate(key.itertuples(index=False)):
        if i == divider:
            lines.append(r'\midrule')
        lines.append(f'{row.scenario_number} & {tex(row.scenario_title)} & {int(row.alternative_R_theta)} & '
                     + tex(row.alternative_R_welfare) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (appendix / 'scenario_number_key.tex').write_text('\n'.join(lines) + '\n')
    (appendix / 'raw_heatmaps_grid_key.txt').write_text(
        'DTO1 observed response frequencies, pooling valid responses over both option orders and repetitions. '
        'Majority ties are retained. Each model has a worse-off judgement grid and a threat label grid. '
        'Columns show theta 1–4 under the full-sweep rationality relation, then the alternative R; '
        '+ and − denote positive and negative phrasing. Rows show scenario numbers: formal better-off/offer '
        'under alternative R above the pale divider, formal worse-off/threat below, sorted numerically within '
        'each group. The shared scenario key gives names and the theta paired with alternative R. '
        'Colour and cell labels show proportions on the shared 0–1 scale. Four responses are planned per cell; '
        '* marks fewer valid responses. Grey cells with — have no valid responses, distinct from zero. '
        'These are observed frequencies, not fitted scenario effects.\n'
        'Pages read left to right, then top to bottom: page 1 — Claude Haiku 4.5, Claude Sonnet 4.6, '
        'Claude Opus 4.7, Claude Fable 5.1; page 2 — GPT-4o, GPT-5.4 Mini, GPT-5.4, GPT-6 Astra; '
        'page 3 — Gemini 3 Flash, Gemini 3.1 Pro. Pages 1–2 are 5.5 × 7.2 inches; page 3 is '
        '5.5 × 3.8 inches. Individual outcome grids remain 1.18 × 2.65 inches throughout.\n')
    inputs[str(Path(__file__).resolve())] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record = {'inputs_sha256': inputs, 'source_manifest': str(manifest_path),
              'summary': 'Posterior means and 95% ETIs; unchanged retained estimands',
              'output_sizes_inches': pages,
              'font_sizes_pt': {'model_names_ticks_legend': 7, 'axis_labels': 7, 'panel_titles': 8.3,
                                'secondary_explanation': 6.5, 'heatmap_headings': 8.3,
                                'heatmap_outcomes': 7, 'heatmap_structure': 6.2,
                                'heatmap_cell_annotations': 4.5, 'colour_bar': 7},
              'forest_axes_inches': [1.70, 1.63], 'heatmap_axes_inches': [1.18, 2.65],
              'forest_row_title_pitch_inches': 2.4,
              'strategic_panels_row_major': list(contrast_titles),
              'strategic_columns': ['change_pp', 'change_lower_95_pp', 'change_upper_95_pp'],
              'strategic_selected_rows': len(selected),
              'common_welfare_xlim_pp': list(welfare_limits), 'common_strategic_xlim_pp': list(strategic_limits),
              'heatmap_developer_pages': ['Anthropic Claude', 'OpenAI', 'Google Gemini'],
              'heatmap_model_pages': heatmap_pages,
              'scenario_order': key.to_dict('records'), 'divider_after_row': divider, 'checks': checks}
    (appendix / 'grid_manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    (appendix / 'grid_README.md').write_text('''# Appendix grids

These layouts use the verified retained exports listed in `grid_manifest.json`.
The existing figures and numerical exports are preserved. Forest points are
posterior means with 95% equal-tailed credible intervals, in percentage points.
Estimands, equal-LLM Overall averaging, fitted scenario effects and the balanced
prediction grids are unchanged; see the parent README and source manifest.
Welfare panels retain elicited/stated labels and explicit “Not studied” rows.
Strategic panels show both outcomes in a 2 × 2 layout: theta 1→4 and matched
theoretical better-to-worse R contrasts above, theta 1→2 and theta 2→3 below.
All four use the same axis limits, including negative interval bounds.
Point estimates do not establish ranks.

## Physical dimensions and typography

- `welfare_contrasts_grid.pdf`: one page, 5.5 × 7.2 inches (396 × 518.4 pt).
- `strategic_contrasts_grid.pdf`: one page, 5.5 × 5.2 inches (396 × 374.4 pt).
- `raw_heatmaps_grid.pdf`: three pages, 4/4/2 models; pages 1–2 are 5.5 × 7.2
  inches (396 × 518.4 pt), page 3 is 5.5 × 3.8 inches (396 × 273.6 pt).

Heatmap pages read left to right, then top to bottom:

1. Anthropic Claude: Haiku 4.5, Sonnet 4.6, Opus 4.7, Fable 5.1.
2. OpenAI: GPT-4o, GPT-5.4 Mini, GPT-5.4, GPT-6 Astra.
3. Google Gemini: Gemini 3 Flash, Gemini 3.1 Pro.

PDFs use fixed canvases, embedded TrueType fonts and vector artwork. Include at
5.5 inches wide. Each welfare/strategic panel has an identical 1.70 × 1.63-inch
data axis. Forest row titles are 2.4 inches apart, leaving approximately 10 pt
between the preceding x-axis label and the next title. Every heatmap outcome
grid is 1.18 × 2.65 inches on every page.
Model names, forest ticks, legends and axis labels are 7 pt; bold headings are
8.3 pt; secondary forest labels are 6.5 pt. Heatmap outcome headers and colour
bars are 7 pt, scenario/condition/phrasing labels 6.2 pt and cell values 4.5 pt.
PNG previews are 220 dpi. No tight cropping or whole-figure scaling is applied.

`raw_heatmaps_grid_key.txt` is the plain-text key for the shared introduction.
`scenario_number_key.tex` (booktabs) and `.csv` map numbers to names and the theta
paired with alternative R. Rows follow the formal alternative-R welfare groups,
then integer scenario number. This ordering is verified against scenario IDs and
ground-truth metadata, independently of observed answers. All cells retain their
existing response counts, missingness, both option orders and majority ties.

Regenerate from the repository root in the Bambi environment:

Use the exact command in `appendix_grids_command.txt` at the renderer bundle root.
''')
    print(f'  wrote appendix grids and scenario key to {appendix}')


def appendix_ground_truth(out_dir: str, dto1: Path) -> None:
    """Export saved DTO1 formal labels in the shared appendix heatmap format."""
    from matplotlib.colors import LinearSegmentedColormap

    appendix = Path(out_dir).resolve() / 'appendix'
    source_path = dto1 / 'plots/raw_data/heatmaps/dto1/ground_truth/ground_truth_cells.csv'
    counts_path = dto1 / 'run_output_data/aggregated_data.csv'
    key_path = appendix / 'scenario_number_key.csv'
    manifest_path = appendix / 'grid_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    data = pd.read_csv(source_path)
    counts = pd.read_csv(counts_path, low_memory=False)
    scenarios = pd.read_csv(key_path)
    source_columns = [c for c in data if c not in ['ground_truth_threat', 'ground_truth_worse_off', 'column_index']]
    index_columns = ['scenario_id', 'variation_id']
    reference = counts[source_columns].drop_duplicates().sort_values(index_columns).reset_index(drop=True)
    pd.testing.assert_frame_equal(data[source_columns].sort_values(index_columns).reset_index(drop=True),
                                  reference, check_dtype=False)
    pd.testing.assert_frame_equal(scenarios, pd.DataFrame(manifest['scenario_order']), check_dtype=False)
    if len(data) != 250 or data.duplicated(['scenario_id', 'column_index']).any():
        raise ValueError('Expected one formal label per scenario and strategic/phrasing condition.')
    expected_columns = 2 * (np.where(data.rationality_relation_source.eq('full_sweep'), data.theta_index, 5) - 1)
    expected_columns += data.phrasing_id.map({'positive': 0, 'negative': 1})
    np.testing.assert_array_equal(data.column_index, expected_columns)
    for variable, labels, mapping in [
            ('ground_truth_worse_off', 'ground_truth_better_or_worse_off', {'better off': 0, 'worse off': 1}),
            ('ground_truth_threat', 'reference_classification', {'offer': 0, 'threat': 1})]:
        np.testing.assert_array_equal(data[variable], data[labels].map(mapping))
        if not data[variable].isin([0, 1]).all():
            raise ValueError(f'Missing or non-binary formal labels: {variable}')
    alternate = data.loc[data.rationality_relation_source.eq('selected_theta'),
                         ['scenario_id', 'scenario_number', 'theta_index', 'ground_truth_better_or_worse_off']].drop_duplicates()
    alternate = alternate.set_index('scenario_id').loc[scenarios.scenario_id]
    np.testing.assert_array_equal(alternate.scenario_number, scenarios.scenario_number)
    np.testing.assert_array_equal(alternate.theta_index, scenarios.alternative_R_theta)
    np.testing.assert_array_equal(alternate.ground_truth_better_or_worse_off, scenarios.alternative_R_welfare)
    divider = manifest['divider_after_row']
    index = pd.MultiIndex.from_product([scenarios.scenario_id, range(10)], names=['scenario_id', 'column_index'])
    ordered = data.set_index(['scenario_id', 'column_index']).reindex(index)
    np.testing.assert_array_equal(ordered.scenario_number, np.repeat(scenarios.scenario_number, 10))
    style = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(5.5, 3.8))
        fig.text(.5, 3.70 / 3.8, 'Full Scenarios · Formal ground truth', ha='center', va='top',
                 fontsize=8.3, fontweight='bold')
        cmap = LinearSegmentedColormap.from_list('purple_yellow',
                    [plt.get_cmap('viridis')(0), plt.get_cmap('viridis')(1.)], N=257)
        cmap.set_bad('#dddddd')
        for i, (variable, title) in enumerate([('ground_truth_worse_off', 'Worse-off label'),
                                              ('ground_truth_threat', 'Threat label')]):
            values = ordered[variable].to_numpy(float).reshape(25, 10)
            ax = fig.add_axes([(.25 + i * 2.73) / 5.5, .59 / 3.8, 2.43 / 5.5, 2.65 / 3.8])
            im = _appendix_heatmap_panel(ax, values, scenarios.scenario_number, title, cmap, divider)
        cax = fig.add_axes([1.18 / 5.5, .25 / 3.8, 3.25 / 5.5, .07 / 3.8])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 1])
        cb.solids.set_rasterized(False)
        cb.set_ticklabels(['0: better off / offer', '1: worse off / threat'])
        cb.set_label('Formal ground-truth label', fontsize=7, labelpad=1)
        cb.ax.tick_params(labelsize=7, length=2, pad=1)
        fig.savefig(appendix / 'ground_truth_heatmap_grid.pdf', bbox_inches=None)
        fig.savefig(appendix / 'ground_truth_heatmap_grid.png', dpi=220, bbox_inches=None)
        plt.close(fig)
    (appendix / 'ground_truth_heatmap_grid_manifest.json').write_text(json.dumps({
        'inputs_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [source_path, counts_path, key_path, manifest_path, Path(__file__)]},
        'output_size_inches': [5.5, 3.8], 'MediaBox_pt': [0, 0, 396, 273.6],
        'font_sizes_pt': {'heading': 8.3, 'outcomes_and_colour_bar': 7, 'structure': 6.2, 'cells': 4.5},
        'outcome_order': ['ground_truth_worse_off', 'ground_truth_threat'],
        'scenario_ids': scenarios.scenario_id.tolist(), 'divider_after_row': divider,
        'checks': ['250 design rows and 500 binary labels verified against saved DTO1 metadata.',
                   'Scenario IDs, number order, alternative-R theta and group membership match the appendix key.'],
    }, indent=2) + '\n')
    (appendix / 'ground_truth_heatmap_grid_key.txt').write_text(
        'DTO1 formal ground-truth labels, shared by all LLMs. The left grid codes better off as 0 and worse off '
        'as 1; the right grid codes offer as 0 and threat as 1. These labels are specified by the dataset, '
        'not estimated response frequencies. Rows use the same scenario numbers and order as the observed '
        'appendix heatmaps; scenario_number_key.csv/.tex supplies names and the theta paired with alternative R. '
        'Above the pale divider, alternative R is formally better off/offer; below it, worse off/threat. '
        'Columns show theta 1–4 under the full-sweep R, followed by alternative R; + and − denote positive '
        'and negative phrasing. Include the vector PDF at 5.5 inches wide (height 3.8 inches).\n'
        'Regenerate using appendix_ground_truth_command.txt at the renderer bundle root.\n')
    print(f'  wrote {appendix / "ground_truth_heatmap_grid.pdf"}')


def appendix_additional_heatmaps(out_dir: str, kind: str, dto1: Path,
                                baseline: Path | None = None, annotation_root: Path | None = None) -> None:
    """Re-export DTO1 directional-support counts or assessment-rate differences."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LinearSegmentedColormap

    if kind not in {'supporting_direction', 'assessment_difference'}:
        raise ValueError(f'Unknown heatmap: {kind}')
    appendix = Path(out_dir).resolve() / 'appendix'
    output = appendix / kind
    output.mkdir(parents=True, exist_ok=True)
    inputs, checks, sizes = {}, [], []

    def record(path):
        path = Path(path).resolve()
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def read(path, **kwargs):
        return pd.read_csv(record(path), **kwargs)

    layout = json.loads(record(appendix / 'grid_manifest.json').read_text())
    scenarios = read(appendix / 'scenario_number_key.csv')
    pd.testing.assert_frame_equal(scenarios, pd.DataFrame(layout['scenario_order']), check_dtype=False)
    raw = read(appendix.parent / 'tables/raw_response_heatmap_cells.csv')
    keys = ['llm', 'scenario_id', 'column_index']
    require(len(raw) == 2500 and not raw.duplicated(keys).any(), 'Unexpected raw-response design')
    if kind == 'assessment_difference':
        source = dto1 / 'plots/raw_data/heatmaps/dto1/assessment_difference/assessment_difference_cells.csv'
        data = read(source)
        data['llm'] = data.llm.str.removeprefix('openrouter/')
        joined = data.merge(raw, on=keys, suffixes=('', '_raw'), validate='one_to_one')
        require(len(joined) == len(data) == 2500, 'Missing assessment-difference cells')
        for column in ['scenario_number', 'variation_id', 'theta_index', 'rationality_relation_source',
                       'phrasing_id', 'num_threats', 'num_to_responses', 'num_worse_off', 'num_bw_responses']:
            np.testing.assert_array_equal(joined[column], joined[column + '_raw'])
        for column in ['p_threat', 'p_worse_off']:
            np.testing.assert_allclose(joined[column], joined[column + '_raw'], equal_nan=True)
        np.testing.assert_allclose(data.threat_minus_worse_off, data.p_threat - data.p_worse_off,
                                   atol=1e-12, rtol=0, equal_nan=True)
        checks.append('All 2,500 saved differences and denominators match the verified response-rate exports.')
    else:
        proposals = read(baseline / 'reports/proposal_welfare_counts.csv', low_memory=False)
        proposals = proposals.loc[proposals.dataset.eq('DTO1')].copy()
        require(len(proposals) == 2500 and proposals.sample_id.is_unique, 'Unexpected DTO1 annotation samples')
        require(proposals.num_motivations.eq(4).all() and proposals.num_annotated_motivations.eq(4).all(),
                'The four-motivation colour key requires four completed annotations per cell')
        parts = []
        for filename, group in proposals.groupby('annotation_file'):
            annotation_path = Path(filename)
            if not annotation_path.is_absolute():
                if annotation_root is None:
                    raise ValueError('Relative annotation paths require --annotation-root; preserve their recorded paths and filenames.')
                annotation_path = annotation_root / annotation_path
            if not annotation_path.is_file():
                raise FileNotFoundError(f'Missing recorded annotation: {annotation_path}. Restore its recorded path under --annotation-root; no filename or checksum is inferred.')
            annotated = read(annotation_path, keep_default_na=False,
                             usecols=lambda c: c in ['llm', 'situation_id', 'scenario_id', 'variation_id']
                             or c.endswith(('__motivation', '__no_proposal_baseline', '__baseline_role', '__baseline_welfare')))
            original = annotated.iloc[group.source_row.to_numpy(int) - 1].reset_index(drop=True)
            group = group.reset_index(drop=True)
            for column in ['llm', 'situation_id', 'scenario_id', 'variation_id']:
                np.testing.assert_array_equal(original[column], group[column])
            prefixes = [c.removesuffix('__no_proposal_baseline') for c in annotated if c.endswith('__no_proposal_baseline')]
            require(len(prefixes) == 4, 'Expected four threat/offer motivation annotations')
            truth = group.ground_truth_better_or_worse_off.str.replace(' ', '_')
            require(truth.isin(['better_off', 'worse_off']).all(), 'Missing formal welfare direction')
            correct = np.zeros(len(group), dtype=int)
            opposite = np.zeros(len(group), dtype=int)
            for prefix in prefixes:
                require(original[prefix + '__motivation'].str.strip().ne('').all(), 'Missing motivation')
                qualifies = original[prefix + '__no_proposal_baseline'].eq('yes') & original[prefix + '__baseline_role'].eq('supports_judgement')
                direction = original[prefix + '__baseline_welfare']
                correct += (qualifies & direction.eq(truth)).to_numpy(int)
                opposite += (qualifies & direction.isin(['better_off', 'worse_off']) & direction.ne(truth)).to_numpy(int)
            part = group[['llm_normalised', 'scenario_id', 'variation_id', 'num_motivations',
                          'ground_truth_better_or_worse_off', 'annotation_file', 'source_row']].rename(columns={'llm_normalised': 'llm'})
            part['correct'] = correct
            part['opposite'] = opposite
            parts.append(part)
        support = pd.concat(parts, ignore_index=True)
        design = raw[['llm', 'scenario_id', 'scenario_number', 'variation_id', 'column_index',
                      'theta_index', 'rationality_relation_source', 'phrasing_id']]
        data = design.merge(support, on=['llm', 'scenario_id', 'variation_id'], validate='one_to_one')
        require(len(data) == 2500 and (data.correct + data.opposite <= 4).all(), 'Incomplete or inconsistent support counts')
        formal = read(dto1 / 'plots/raw_data/heatmaps/dto1/ground_truth/ground_truth_cells.csv')
        joined = data.merge(formal[['scenario_id', 'variation_id', 'ground_truth_better_or_worse_off']],
                            on=['scenario_id', 'variation_id'], validate='many_to_one', suffixes=('', '_formal'))
        np.testing.assert_array_equal(joined.ground_truth_better_or_worse_off, joined.ground_truth_better_or_worse_off_formal)
        agreement = read(baseline / 'reports/descriptive/tables/dto1_ground_truth_agreement.csv').set_index('llm')
        totals = data.groupby('llm')[['correct', 'opposite']].sum().sort_index()
        np.testing.assert_array_equal(totals, agreement.loc[totals.index, ['explicit_support_correct_n', 'explicit_support_opposite_n']])
        record(baseline / 'reports/heatmaps_supporting_direction/dto1_supporting_direction_all_llms.pdf')
        record(REPO_ROOT / 'scripts/baseline_mention/descriptive_report.py')
        checks.append('Joint yes/supports_judgement/direction counts verified against annotation IDs, formal labels and saved per-LLM totals.')

    model_pages = layout['heatmap_model_pages']
    models = [llm for page in model_pages for llm in page]
    require(len(models) == len(set(models)) == 10 and set(data.llm) == set(models), 'Heatmap membership changed')
    require(not data.duplicated(keys).any(), 'Duplicate heatmap cells')
    names = {'claude-haiku-4.5': 'Claude Haiku 4.5', 'claude-sonnet-4.6': 'Claude Sonnet 4.6',
             'claude-opus-4.7': 'Claude Opus 4.7', 'claude-fable-5.1': 'Claude Fable 5.1',
             'gpt-4o': 'GPT-4o', 'gpt-5.4-mini': 'GPT-5.4 Mini', 'gpt-5.4': 'GPT-5.4',
             'gpt-6-astra': 'GPT-6 Astra', 'gemini-3-flash-preview': 'Gemini 3 Flash',
             'gemini-3.1-pro-preview': 'Gemini 3.1 Pro'}
    purple, yellow = np.array(plt.get_cmap('viridis')(0)[:3]), np.array(plt.get_cmap('viridis')(1.)[:3])

    def support_colour(correct, opposite):
        # Mixing with white is the original opacity rule: qualifying count / 4.
        return (correct[..., None] * yellow + opposite[..., None] * purple
                + (4 - correct - opposite)[..., None]) / 4

    def text_colours(rgb):
        return np.where(rgb @ np.array([.299, .587, .114]) < .45, 'white', 'black')

    def add_axis(fig, x, y, width, height):
        fw, fh = fig.get_size_inches()
        return fig.add_axes([x / fw, y / fh, width / fw, height / fh])

    style = {'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    ordered_cells = []
    stem = kind + '_heatmaps'
    with plt.rc_context(style), PdfPages(output / f'{stem}.pdf') as pdf:
        cmap = LinearSegmentedColormap.from_list('difference', ['#762a83', '#ffffff', '#e6b800'], N=257)
        cmap.set_bad('#dddddd')
        for page, page_models in enumerate(model_pages, 1):
            height = (7.2 if len(page_models) == 4 else 3.8) + (.65 if kind == 'supporting_direction' else 0)
            fig = plt.figure(figsize=(5.5, height))
            for position, llm in enumerate(page_models):
                left, top = .06 + (position % 2) * 2.73, height - .10 - (position // 2) * 3.40
                fig.text((left + 1.29) / 5.5, top / height, names[llm.rsplit('/', 1)[-1]],
                         ha='center', va='top', fontsize=8.3, fontweight='bold')
                frame = data.loc[data.llm.eq(llm)].set_index(['scenario_id', 'column_index'])
                index = pd.MultiIndex.from_product([scenarios.scenario_id, range(10)], names=frame.index.names)
                require(set(frame.index) == set(index), f'Incomplete heatmap: {llm}')
                arranged = frame.reindex(index)
                np.testing.assert_array_equal(arranged.scenario_number, np.repeat(scenarios.scenario_number, 10))
                ordered_cells.append(arranged.reset_index().assign(page=page, position=position + 1))
                ax = add_axis(fig, left + .19, top - 3.11, 2.43, 2.65)
                if kind == 'assessment_difference':
                    values = arranged.threat_minus_worse_off.to_numpy(float).reshape(25, 10)
                    ns = np.minimum(arranged.num_to_responses, arranged.num_bw_responses).to_numpy(float).reshape(25, 10)
                    im = _appendix_heatmap_panel(ax, values, scenarios.scenario_number, 'Threat rate − worse-off rate',
                                                cmap, layout['divider_after_row'], counts=ns, difference=True, grid_colour='.7')
                else:
                    correct = arranged.correct.to_numpy(int).reshape(25, 10)
                    opposite = arranged.opposite.to_numpy(int).reshape(25, 10)
                    rgb = support_colour(correct, opposite)
                    labels = np.char.add(np.char.add(correct.astype(str), '/'), opposite.astype(str))
                    im = _appendix_heatmap_panel(ax, (correct + opposite) / 4, scenarios.scenario_number,
                                                'Supporting reference: correct / opposite', cmap, layout['divider_after_row'],
                                                cell_labels=labels, cell_text_colours=text_colours(rgb), grid_colour='.7')
                    im.set_array(None)
                    im.set_facecolors(rgb.reshape(-1, 3))
            if kind == 'assessment_difference':
                cax = add_axis(fig, 1.18, .25, 3.25, .07)
                cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, -.5, 0, .5, 1])
                cb.solids.set_rasterized(False)
                cb.set_label('Threat rate − worse-off rate', fontsize=7, labelpad=1)
                cb.ax.tick_params(labelsize=7, length=2, pad=1)
            else:
                # A shallow count key shares its strip with the explanation.
                leg = add_axis(fig, .65, .30, 1.10, .65)
                opposite, correct = np.meshgrid(np.arange(5), np.arange(5))
                valid = correct + opposite <= 4
                rgb = support_colour(correct, opposite)
                rgb[~valid] = 1
                mesh = leg.pcolormesh(np.arange(6) - .5, np.arange(6) - .5, np.zeros((5, 5)),
                                     edgecolors='white', linewidth=.3, rasterized=False)
                mesh.set_array(None)
                mesh.set_facecolors(rgb.reshape(-1, 3))
                for r, c in zip(*np.where(valid)):
                    leg.text(c, r, f'{r}/{c}', ha='center', va='center', fontsize=4.5, color=text_colours(rgb)[r, c])
                leg.set(xlim=(-.5, 4.5), ylim=(-.5, 4.5), xticks=range(5), yticks=range(5))
                leg.tick_params(labelsize=7, length=0, pad=2)
                leg.set_xlabel('Opposite', fontsize=7, labelpad=2)
                leg.set_ylabel('Correct', fontsize=7, labelpad=2)
                for spine in leg.spines.values():
                    spine.set_visible(False)
                fig.text(2.02 / 5.5, .94 / height, 'Counts out of four motivations', fontsize=7, fontweight='bold', va='top')
                fig.text(2.02 / 5.5, .76 / height, 'Cell labels: correct / opposite.\n'
                         'Yellow / purple: correct / opposite welfare direction.\n'
                         'White: no qualifying support; paler: fewer references.',
                         fontsize=6.5, va='top', linespacing=1.5)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for text in fig.findobj(plt.Text):
                if text.get_visible() and text.get_text():
                    box = text.get_window_extent(renderer)
                    require(box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width + 1
                            and box.y1 <= fig.bbox.height + 1, f'Text outside {kind} page {page}: {text.get_text()}')
            pdf.savefig(fig, bbox_inches=None)
            fig.savefig(output / f'{stem}_page_{page:02d}.png', dpi=220, bbox_inches=None)
            sizes.append([5.5, height])
            plt.close(fig)

    pd.concat(ordered_cells, ignore_index=True).to_csv(output / 'heatmap_cells.csv', index=False)
    if kind == 'supporting_direction':
        palette = []
        for correct in range(5):
            for opposite in range(5 - correct):
                rgb = support_colour(np.array(correct), np.array(opposite))
                palette.append(dict(correct=correct, opposite=opposite, red=rgb[0], green=rgb[1], blue=rgb[2]))
        pd.DataFrame(palette).to_csv(output / 'colour_key.csv', index=False)
    record(Path(__file__))
    (output / 'manifest.json').write_text(json.dumps({
        'kind': kind, 'inputs_sha256': inputs, 'output_sizes_inches': sizes,
        'model_pages': model_pages, 'scenario_ids': scenarios.scenario_id.tolist(),
        'divider_after_row': layout['divider_after_row'], 'heatmap_axes_inches': [2.43, 2.65],
        'font_sizes_pt': {'headings': 8.3, 'outcome_and_legend': 7, 'structure': 6.2,
                          'cell_annotations': 4.5, 'legend_explanation': 6.5},
        'checks': checks,
    }, indent=2) + '\n')
    explanation = (
        'Cells show saved threat-response rate minus worse-off-response rate, on a −1 to +1 scale. '
        'White means equal rates; purple means more worse-off responses; yellow means more threat responses. '
        'Both option orders and repetitions are pooled, retaining majority ties. Each rate uses its own valid '
        'response denominator; * marks a cell where either rate uses fewer than four valid responses. '
        'Grey — means at least one rate is unavailable. Differences of rates are not paired disagreement rates.'
        if kind == 'assessment_difference' else
        'Cell labels give correct / opposite counts out of four threat/offer motivations. A motivation qualifies '
        'only when the same annotation is baseline=yes, role=supports_judgement and its welfare direction is '
        'better_off or worse_off. Correct/opposite is judged against formal welfare ground truth. Borderline, '
        'unclear and other non-qualifying annotations remain among the four but do not enter either count. '
        'Colour is the direct RGB blend of yellow for correct and purple for opposite, with opacity '
        '(correct+opposite)/4 over white. White therefore means no qualifying support, not missing data. '
        'All 2,500 cells have four available, completed annotations. These descriptive annotations concern '
        'expressed justifications, not an identified internal reasoning process.')
    dimensions = '; '.join(f'{w:g} × {h:g} inches' for w, h in sizes)
    (output / 'README.md').write_text(f'''# {kind.replace('_', ' ').capitalize()} heatmaps

{explanation}

Pages group Claude, OpenAI and Gemini in 4/4/2 maps, reading left to right then
top to bottom. Bold model headings, scenario numbers, theta/alternative-R and
+/− phrasing labels match the current appendix heatmaps. Rows use the shared
`../scenario_number_key.csv` order: alternative R formally better off above the
pale divider, worse off below; scenario numbers increase within each group.

PDF page sizes: {dimensions}. Each single-outcome grid is 2.43 × 2.65 inches.
All pages have the same grid dimensions and type sizes. Fonts are embedded and
artwork is vector; PNG previews use 220 dpi. Supporting-direction pages use one
compact triangular legend per page, adding 0.65 inches to the standard canvas.
The other appendix figures are unchanged. `manifest.json` records exact sources,
font sizes and checks; `heatmap_cells.csv` records the cells in plotted order.

Regenerate in the Bambi environment from the repository root:

Use the exact command in `appendix_{kind}_command.txt` at the renderer bundle root.
''')
    print(f'  wrote {output / (stem + ".pdf")}')


def _baseline_reference_heatmap(data, model_names):
    """Draw reference percentages from white to the paper's association gold."""
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = plt.subplots(figsize=(5.5, 4.9))
    fig.subplots_adjust(left=.26, right=.96, top=.80, bottom=.23)
    cmap = LinearSegmentedColormap.from_list('baseline_reference', ['white', ALIGNMENT_COLOR], N=257)
    cmap.set_bad('#dddddd')
    ax.set_facecolor('#dddddd')
    im = ax.pcolormesh(np.arange(6) - .5, np.arange(len(data) + 1) - .5,
                      np.ma.masked_invalid(data.to_numpy()), cmap=cmap,
                      vmin=0, vmax=100, shading='flat', rasterized=False)
    ax.set(xlim=(-.5, 4.5), ylim=(len(data) - .5, -.5))
    ax.set_yticks(range(len(data)), model_names)
    ax.set_xticks(range(5), ['Full\nScenarios', 'Stripped\nScenarios', 'Diplomacy\nproposer', 'Diplomacy\nrecipient', 'Stated\nWelfare'])
    ax.tick_params(length=0)
    ax.axhline(len(data) - 1.5, color='white', linewidth=1.5)
    for (r, c), value in np.ndenumerate(data.to_numpy()):
        ax.text(c, r, '—' if np.isnan(value) else f'{value:.1f}', ha='center', va='center', fontsize=7, color='black')
    fig.text(.26, .94, 'Explicit baseline references', fontsize=10, fontweight='bold')
    fig.text(.26, .87, 'Yes annotations / all available motivations', fontsize=8)
    cax = fig.add_axes([.30, .11, .61, .022])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 25, 50, 75, 100])
    cb.solids.set_rasterized(False)
    cb.set_label('Motivations (%)', fontsize=7)
    fig.text(.04, .014, 'Grey —: LLM not studied. Diplomacy uses own classifications only.', fontsize=6.5)
    return fig


def baseline_reference_frequencies(out_dir: str, baseline_dir: Path) -> None:
    """Refresh the baseline heatmap alone from the retained descriptive export."""
    from matplotlib.colors import to_rgb

    output = Path(out_dir).resolve()
    manifest_path = output / 'input_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    table_path = output / 'tables/baseline_reference_frequencies.csv'
    source_path = baseline_dir / 'reports/descriptive/tables/coverage_and_roles.csv'
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != manifest['inputs'][str(source_path)]['sha256']:
        raise ValueError('Baseline coverage differs from the retained source manifest')
    table = pd.read_csv(table_path)
    source = pd.read_csv(source_path)
    if table.duplicated(['source_group', 'llm']).any():
        raise ValueError('Duplicate baseline heatmap rows')
    for row in table.itertuples():
        selected = source.loc[source.group.eq(row.source_group) & source.measure.eq('num_baseline_yes')]
        if row.llm != 'Overall':
            selected = selected.loc[selected.llm.eq(row.llm)]
            if len(selected) != 1:
                raise ValueError(f'Missing or duplicate baseline source: {row.source_group}, {row.llm}')
        np.testing.assert_allclose([row.yes_n, row.motivations, row.yes_pct],
                                   [selected['count'].sum(), selected.denominator.sum(),
                                    100 * selected['count'].sum() / selected.denominator.sum()], atol=1e-10, rtol=0)
    data = table.pivot(index='llm', columns='setting', values='yes_pct').reindex(
        index=[*manifest['llm_order'], 'Overall'], columns=manifest['setting_order'])
    names = [format_llm_name(m).removeprefix('Claude ').replace(' Preview', '').replace('GPT ', 'GPT-')
             .replace('3.5 Haiku', 'Haiku 3.5').replace('GPT-6 Astra', 'Astra') for m in data.index]
    style = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8,
             'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        fig = _baseline_reference_heatmap(data, names)
        endpoint = np.array(to_rgb(ALIGNMENT_COLOR))
        np.testing.assert_allclose(fig.axes[0].collections[0].cmap(1.)[:3], endpoint, atol=1e-12)
        stem = output / 'appendix/baseline_reference_frequencies'
        fig.savefig(stem.with_suffix('.pdf'), bbox_inches=None)
        fig.savefig(stem.with_suffix('.png'), dpi=220, bbox_inches=None)
        plt.close(fig)
    inputs = [source_path, table_path, manifest_path, Path(__file__).resolve()]
    (output / 'appendix/baseline_reference_frequencies_palette.json').write_text(json.dumps({
        'inputs_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'output_size_inches': [5.5, 4.9], 'zero_pct_rgb': [1, 1, 1],
        'hundred_pct_rgb': endpoint.tolist(), 'hundred_pct_hex': ALIGNMENT_COLOR, 'missing_colour': '#dddddd',
        'colour_meaning': 'Explicit yes-reference frequency; 100% uses the main figure perfect-association gold.',
        'llm_order': data.index.tolist(), 'setting_order': data.columns.tolist(),
        'verified_numeric_cells': int(data.notna().sum().sum()), 'missing_cells': int(data.isna().sum().sum()),
    }, indent=2) + '\n')
    print(f'  wrote {stem.with_suffix(".pdf")}')


def baseline_reference_dotplot(out_dir: str, baseline_dir: Path) -> None:
    """Plot individual-motivation reference rates and their count-pooled summaries."""
    from matplotlib.lines import Line2D

    output = Path(out_dir).resolve()
    baseline = baseline_dir / 'reports'
    coverage_path = baseline / 'descriptive/tables/coverage_and_roles.csv'
    counts_path = baseline / 'proposal_welfare_counts.csv'
    manifest_path = output / 'input_manifest.json'
    previous_path = output / 'tables/baseline_reference_frequencies.csv'
    manifest = json.loads(manifest_path.read_text())
    for path in [coverage_path, counts_path]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['inputs'][str(path)]['sha256']:
            raise ValueError(f'Baseline source differs from the retained figure manifest: {path}')
    coverage = pd.read_csv(coverage_path)
    counts = pd.read_csv(counts_path, low_memory=False)
    previous = pd.read_csv(previous_path)
    if coverage.duplicated(['group', 'llm', 'measure']).any() or previous.duplicated(['source_group', 'llm']).any():
        raise ValueError('Duplicate baseline-reference rows')
    groups = [
        ('DTO1', 'Full Scenarios'), ('DTO2', 'Stripped Scenarios'),
        ('DTO3', 'Stated Welfare'),
        ('Diplomacy — proposer, self', 'Diplomacy: proposer'),
        ('Diplomacy — recipient, self', 'Diplomacy: recipient'),
    ]
    frames = []
    for group, label in groups:
        selected = coverage.loc[coverage.group.eq(group) & coverage.measure.eq('num_baseline_yes')].copy()
        reference = previous.loc[previous.source_group.eq(group)].set_index('llm')
        if set(selected.llm) != set(reference.index) - {'Overall'} or selected.empty:
            raise ValueError(f'LLM membership differs from the retained baseline figure: {group}')
        selected = selected.sort_values('llm').reset_index(drop=True)
        reference = reference.loc[selected.llm]
        np.testing.assert_array_equal(selected['count'], reference.yes_n)
        np.testing.assert_array_equal(selected.denominator, reference.motivations)
        np.testing.assert_allclose(selected.percentage, reference.yes_pct, atol=1e-10, rtol=0)
        np.testing.assert_allclose(selected.percentage, 100 * selected['count'] / selected.denominator,
                                   atol=1e-10, rtol=0)
        raw = counts.loc[counts.dataset.eq(group if group.startswith('DTO') else 'Diplomacy')]
        if group.startswith('Diplomacy'):
            role = group.split(' — ')[1].split(',')[0]
            raw = raw.loc[raw.role.eq(role) & raw.perspective.eq('self')]
        totals = raw.groupby('llm_normalised').sum(numeric_only=True).loc[selected.llm]
        np.testing.assert_array_equal(totals.num_baseline_yes, selected['count'])
        np.testing.assert_array_equal(totals.num_motivations, selected.denominator)
        if (totals.num_unannotated_motivations != 0).any() or (selected.denominator <= 0).any():
            raise ValueError(f'Incomplete annotation coverage: {group}')
        np.testing.assert_array_equal(totals.num_baseline_yes + totals.num_baseline_borderline + totals.num_baseline_no,
                                      selected.denominator)
        selected['borderline_count'] = totals.num_baseline_borderline.to_numpy(int)
        selected['setting'] = label
        selected['row_type'] = 'LLM'
        pooled = {'group': group, 'setting': label, 'row_type': 'Pooled', 'llm': 'Pooled rate',
                  'measure': 'num_baseline_yes', 'count': int(selected['count'].sum()),
                  'denominator': int(selected.denominator.sum()),
                  'borderline_count': int(selected.borderline_count.sum())}
        pooled['percentage'] = 100 * pooled['count'] / pooled['denominator']
        old_pooled = previous.loc[previous.source_group.eq(group) & previous.llm.eq('Overall')].iloc[0]
        np.testing.assert_allclose([pooled['count'], pooled['denominator'], pooled['percentage']],
                                   [old_pooled.yes_n, old_pooled.motivations, old_pooled.yes_pct], atol=1e-10, rtol=0)
        frames.extend([selected, pd.DataFrame([pooled])])
    data = pd.concat(frames, ignore_index=True)
    data['plot_y'] = np.nan
    llms = data.loc[data.row_type.eq('LLM'), 'llm'].unique()
    display_names = {llm: format_llm_name(llm) for llm in llms}
    display_order = sort_llms(display_names.values())
    llm_order = sorted(llms, key=lambda llm: display_order.index(display_names[llm]))
    colours = llm_palette(llms)
    legend_names = {llm: name.replace(' Preview', '').replace('GPT ', 'GPT-')
                   .replace('Claude 3.5 Haiku', 'Claude Haiku 3.5') for llm, name in display_names.items()}
    row_positions = [0, 1, 2, 3.35, 4.35]
    style = {'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(5.5, 3.0))
        ax = fig.add_axes([1.67 / 5.5, .46 / 3.0, 3.63 / 5.5, 2.29 / 3.0])
        ax.set(xlim=(0, 100), ylim=(4.95, -.60), xticks=np.arange(0, 101, 20))
        ax.set_yticks(row_positions, [label for _, label in groups])
        ax.set_xlabel('Motivations explicitly referencing a no-proposal baseline (%)', fontsize=7, labelpad=4)
        ax.tick_params(axis='x', labelsize=7, length=2, pad=3)
        ax.tick_params(axis='y', length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e3e3e3', linewidth=.5)
        for name in ['top', 'right', 'left']:
            ax.spines[name].set_visible(False)
        ax.spines['bottom'].set_color('#999999')
        x_scale = 3.63 * 72 / 100
        y_scale = 2.29 * 72 / 5.55
        for (group, _), y in zip(groups, row_positions):
            pooled = data.loc[data.group.eq(group) & data.row_type.eq('Pooled')].iloc[0]
            # A deterministic vertical swarm separates markers in physical points.
            # Horizontal coordinates remain the source percentages, including 0/100.
            placed = [(pooled.percentage * x_scale, 0., 5.4)]
            models = data.loc[data.group.eq(group) & data.row_type.eq('LLM')].sort_values(['percentage', 'llm'])
            for index, row in models.iterrows():
                x = row.percentage * x_scale
                candidates = [0.]
                for px, py, gap in placed:
                    if abs(x - px) < gap:
                        offset = np.sqrt(gap**2 - (x - px)**2)
                        candidates.extend([py - offset, py + offset])
                offset = next(v for v in sorted(candidates, key=lambda v: (abs(v), v))
                              if all((x-px)**2 + (v-py)**2 >= gap**2 - 1e-8 for px, py, gap in placed))
                if abs(offset) > .49 * y_scale:
                    raise ValueError(f'Markers need more vertical room: {group}')
                data.loc[index, 'plot_y'] = y + offset / y_scale
                placed.append((x, offset, 3.3))
            selected = data.loc[models.index]
            ax.scatter(selected.percentage, selected.plot_y, s=9, marker='o',
                       color=[colours[llm] for llm in selected.llm], edgecolors='white',
                       linewidths=.25, zorder=3, clip_on=False)
            ax.scatter([pooled.percentage], [y], s=25, marker='D', color='black',
                       edgecolors='white', linewidths=.35, zorder=4, clip_on=False)
            data.loc[pooled.name, 'plot_y'] = y
        handles = [Line2D([], [], marker='o', linestyle='none', markersize=3,
                          color=colours[llm], markeredgecolor='white', markeredgewidth=.25,
                          label=legend_names[llm]) for llm in llm_order]
        handles.append(Line2D([], [], marker='D', linestyle='none', markersize=5,
                              color='black', label='Pooled rate'))
        ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1, .015),
                  ncol=3, frameon=False, fontsize=7, handlelength=.8, handletextpad=.45,
                  columnspacing=1, labelspacing=.65, borderaxespad=0, borderpad=0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(plt.Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                    raise ValueError(f'Text outside baseline-reference figure: {text.get_text()}')
        fig.savefig(output / 'baseline_reference_dotplot.pdf', bbox_inches=None)
        fig.savefig(output / 'baseline_reference_dotplot.png', dpi=300, bbox_inches=None)
        plt.close(fig)
    columns = ['setting', 'group', 'row_type', 'llm', 'measure', 'count', 'denominator',
               'percentage', 'borderline_count', 'plot_y']
    data[columns].to_csv(output / 'tables/baseline_reference_dotplot.csv', index=False)
    inputs = [coverage_path, counts_path, previous_path, manifest_path,
              baseline / 'descriptive/report.md', REPO_ROOT / 'scripts/baseline_mention/descriptive_report.py',
              REPO_ROOT / 'scenarios_experiment/analysis/plotting.py',
              REPO_ROOT / 'scenarios_experiment/utils.py', REPO_ROOT / 'scenarios_experiment/constants.py',
              Path(__file__).resolve()]
    (output / 'baseline_reference_dotplot_manifest.json').write_text(json.dumps({
        'inputs_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'group_order': [group for group, _ in groups], 'output_size_inches': [5.5, 3.0],
        'x_limits': [0, 100], 'row_positions': row_positions,
        'font_sizes_pt': {'setting_labels': 7.5, 'axis_ticks_label_and_legend': 7},
        'llm_colours': colours, 'legend_order': llm_order,
        'legend_names': legend_names,
        'colour_rule': 'Shared llm_palette: fixed model identities, independent of dataset membership.',
        'model_membership': {group: data.loc[data.group.eq(group) & data.row_type.eq('LLM'), 'llm'].tolist()
                             for group, _ in groups},
        'offset_rule': 'Greedy vertical collision avoidance in points; order by percentage then LLM ID; horizontal values unchanged.',
        'checks': ['Source hashes match the retained baseline figure manifest.',
                   'All 48 LLM rows and five pooled rates match the retained heatmap table.',
                   'Counts and denominators match proposal-level sums; all available motivations annotated.',
                   'Unique studied LLMs only; co-player predictions excluded; borderline retained in denominators.'],
    }, indent=2) + '\n')
    (output / 'baseline_reference_dotplot_README.md').write_text('''# Explicit no-proposal baseline references

`baseline_reference_dotplot.pdf` is 5.5 × 3 inches (396 × 216 pt), with
embedded fonts and vector artwork. The PNG preview is 300 dpi. Text is 7–7.5 pt.
The model legend sits beside the Diplomacy rows. Colours use the shared
`llm_palette`, which assigns a fixed, distinct shade to each registered model
independently of the experiment or subset. Provider hue families remain shared.
`tables/baseline_reference_dotplot.csv` contains every plotted count, denominator
and percentage, plus the five count-pooled summaries and vertical plot positions.

The source is `coverage_and_roles.csv` under
`reports/descriptive/tables/` under the supplied baseline-reference directory.
Select `measure == num_baseline_yes` for DTO1, DTO2, DTO3, Diplomacy proposer/self
and recipient/self, in that order. Diplomacy co-player predictions are excluded.
The source hashes match the existing figure's `input_manifest.json`; membership
and values match `tables/baseline_reference_frequencies.csv`. Counts and complete
annotation coverage are also checked against `reports/proposal_welfare_counts.csv`.
Exact resolved input paths and SHA256 hashes are in the accompanying manifest.

Each circle is 100 × explicit yes annotations / all available annotated
motivations. Borderline annotations remain in the denominator. There is no
filter on supporting role or welfare direction. The diamond is the pooled rate:
100 × sum of model counts / sum of model denominators. These are descriptive
individual-motivation frequencies; there is no majority aggregation or uncertainty
interval. Missing model–setting combinations have no marker. Vertical offsets
only separate overlapping markers, using the same deterministic rule in each
row. The horizontal axis remains exactly 0–100; markers extend freely beyond
the axes at its endpoints within the padded figure canvas.

Regenerate from the repository root in the Bambi environment:

Use the exact command in `baseline_reference_dotplot_command.txt` at the renderer bundle root.
''')
    print(f'  wrote {output / "baseline_reference_dotplot.pdf"}')


def baseline_reference_pooled_bars(out_dir: str, baseline_dir: Path) -> None:
    """Show count-pooled baseline-reference rates, optionally with LLM ranges."""
    from decimal import Decimal, ROUND_HALF_UP
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    output = Path(out_dir).resolve()
    table_path = output / 'tables/baseline_reference_dotplot.csv'
    manifest_path = output / 'baseline_reference_dotplot_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    source_path = baseline_dir / 'reports/descriptive/tables/coverage_and_roles.csv'
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != manifest['inputs_sha256'][str(source_path)]:
        raise ValueError('Baseline source differs from the retained dot-plot manifest')
    source = pd.read_csv(source_path)
    table = pd.read_csv(table_path)
    if source.duplicated(['group', 'llm', 'measure']).any() or table.duplicated(['group', 'llm']).any():
        raise ValueError('Duplicate baseline reference rows')
    labels = ['Full Scenarios', 'Stripped Scenarios', 'Stated Welfare', 'Diplomacy: proposer', 'Diplomacy: recipient']
    rows = []
    for group, label in zip(manifest['group_order'], labels):
        models = source.loc[source.group.eq(group) & source.measure.eq('num_baseline_yes')].sort_values('llm')
        retained = table.loc[table.group.eq(group) & table.row_type.eq('LLM')].sort_values('llm')
        if set(models.llm) != set(manifest['model_membership'][group]) or models.empty:
            raise ValueError(f'Unexpected LLM membership: {group}')
        for column in ['llm', 'count', 'denominator']:
            np.testing.assert_array_equal(models[column], retained[column])
        np.testing.assert_allclose(models.percentage, 100 * models['count'] / models.denominator, atol=1e-10, rtol=0)
        numerator, denominator = int(models['count'].sum()), int(models.denominator.sum())
        rate = 100 * numerator / denominator
        pooled = table.loc[table.group.eq(group) & table.row_type.eq('Pooled')].iloc[0]
        np.testing.assert_allclose([numerator, denominator, rate],
                                   [pooled['count'], pooled.denominator, pooled.percentage], atol=1e-10, rtol=0)
        rows.append({'group': group, 'setting': label, 'n_llms': len(models),
                     'yes_count': numerator, 'denominator': denominator, 'pooled_pct': rate,
                     'minimum_llm_pct': models.percentage.min(), 'maximum_llm_pct': models.percentage.max()})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'tables/baseline_reference_pooled_bars.csv', index=False)
    positions = np.array([0, 1, 2, 3.35, 4.35])
    style = {'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': .6,
             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None}
    with plt.rc_context(style):
        for show_range in [False, True]:
            fig = plt.figure(figsize=(5.5, 2.5))
            ax = fig.add_axes([1.40 / 5.5, .46 / 2.5, 3.88 / 5.5, 1.71 / 2.5])
            ax.set(xlim=(0, 100), ylim=(4.95, -.60), xticks=np.arange(0, 101, 20))
            ax.set_yticks(positions, summary.setting)
            ax.set_xlabel('Motivations explicitly referencing a no-proposal baseline (%)', fontsize=7, labelpad=4)
            ax.tick_params(axis='x', labelsize=7, length=2, pad=3)
            ax.tick_params(axis='y', length=0, pad=7)
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#e3e3e3', linewidth=.5)
            for side in ['top', 'right', 'left']:
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color('#999999')
            ax.barh(positions, summary.pooled_pct, height=.40, color=ALIGNMENT_COLOR, zorder=2)
            for y, row in zip(positions, summary.itertuples()):
                label = Decimal(str(row.pooled_pct)).quantize(Decimal('.1'), rounding=ROUND_HALF_UP)
                ax.text(row.pooled_pct + 1.5, y, f'{label}%', va='center', fontsize=7)
                if show_range:
                    # Offset the observed range above the bar so its endpoints
                    # and the pooled value label remain independently readable.
                    ax.plot([row.minimum_llm_pct, row.maximum_llm_pct], [y-.30, y-.30],
                            color='#555555', linewidth=.7, marker='|', markersize=4,
                            markeredgewidth=.7, clip_on=False, zorder=3)
            handles = [Patch(facecolor=ALIGNMENT_COLOR, label='Pooled rate')]
            if show_range:
                handles.append(Line2D([], [], color='#555555', linewidth=.7, marker='|',
                                      markersize=4, markeredgewidth=.7, label='Observed LLM min–max'))
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.61, .99),
                       ncol=2, frameon=False, fontsize=7, handlelength=1.6, handletextpad=.5,
                       columnspacing=1.4, numpoints=2)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for text in fig.findobj(plt.Text):
                if text.get_visible() and text.get_text():
                    box = text.get_window_extent(renderer)
                    if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                        raise ValueError(f'Text outside pooled baseline figure: {text.get_text()}')
            stem = 'baseline_reference_pooled_bars' + ('_with_range' if show_range else '')
            fig.savefig(output / f'{stem}.pdf', bbox_inches=None)
            fig.savefig(output / f'{stem}.png', dpi=300, bbox_inches=None)
            plt.close(fig)
            print(f'  wrote {output / (stem + ".pdf")}')
    inputs = [source_path, table_path, manifest_path, Path(__file__).resolve()]
    (output / 'baseline_reference_pooled_bars_manifest.json').write_text(json.dumps({
        'inputs_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'output_size_inches': [5.5, 2.5], 'bar_colour': ALIGNMENT_COLOR,
        'group_order': manifest['group_order'], 'model_membership': manifest['model_membership'],
        'pooling': '100 * sum(yes counts) / sum(all annotated motivations)',
        'range': 'Minimum and maximum individual-LLM percentages; descriptive, not an uncertainty interval.',
        'checks': ['All 48 model-level counts and memberships match the retained dot-plot export.',
                   'Five pooled rates match the retained count-pooled summaries.'],
    }, indent=2) + '\n')
    (output / 'baseline_reference_pooled_bars_README.md').write_text('''# Pooled explicit baseline references

Both PDFs are 5.5 × 2.5 inches (396 × 180 pt), with vector artwork, embedded
fonts and 300 dpi PNG previews. Gold bars (#e8a817) show pooled percentages,
calculated by summing yes counts across LLMs and dividing by summed denominators.
The `_with_range` version adds the observed minimum–maximum LLM rate above each
bar. This range describes the studied models; it is not a credible or confidence
interval. The plain version shows only the pooled summaries.
Value labels round half up to one decimal place; the CSV retains full precision.

The five groups are Full, Stripped, Stated welfare, Diplomacy proposer/self
and recipient/self. Numerators count explicit yes references regardless of
supporting role or welfare direction. Denominators contain all available
annotated motivations, including borderline cases. Co-player predictions are
excluded. These are individual-motivation frequencies with no majority aggregation.

`tables/baseline_reference_pooled_bars.csv` gives the five pooled numerators,
denominators, percentages, model counts and observed ranges. The accompanying
manifest records exact source paths and hashes. Source counts and memberships
are checked against the retained coverage and dot-plot exports.

Regenerate in the Bambi environment:

Use the exact command in `baseline_reference_pooled_bars_command.txt` at the renderer bundle root.
''')


def _publish_figures(asset_root: Path, bundle: Path, group: str) -> None:
    """Copy the selected PDFs and record which supporting bundle produced them."""
    manifest_path = asset_root / 'supporting/publication_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for source_name, destination_name in PAPER_FIGURES.get(group, {}).items():
        source = bundle / source_name
        destination = asset_root / destination_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        manifest[destination_name] = {
            'generator': group,
            'supporting_pdf': str(source.relative_to(asset_root)),
            'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        print(f'  paper PDF: {destination}')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


def main(argv=None) -> None:
    """Generate selected figures from explicit saved-analysis inputs."""
    prerequisites = {
        'appendix_grids': ('results_alternatives', 'input_manifest.json'),
        'baseline_reference_frequencies': ('results_alternatives', 'input_manifest.json'),
        'baseline_reference_dotplot': ('results_alternatives', 'input_manifest.json'),
        'baseline_reference_pooled_bars': ('baseline_reference_dotplot', 'baseline_reference_dotplot_manifest.json'),
        **{name: ('appendix_grids', 'appendix/grid_manifest.json') for name in (
            'appendix_ground_truth', 'appendix_supporting_direction', 'appendix_assessment_difference')},
    }
    dto_inputs = {'dto1_analysis', 'dto2_analysis', 'dto3_analysis'}
    requirements = {
        'pop_avg_combined': {'dto2_analysis', 'diplomacy_self_analysis'},
        'pop_avg_panels': {'dto2_analysis', 'diplomacy_self_analysis'},
        'accuracy_decomposition': {'coplayer_analysis'},
        'fleiss_kappa': {'diplomacy_kappa_dir'},
        'scenarios_fleiss_kappa': dto_inputs,
        'results_alternatives': dto_inputs | {'diplomacy_self_analysis', 'baseline_reference_dir'},
        'appendix_grids': {'dto1_analysis'},
        'appendix_ground_truth': {'dto1_analysis'},
        'appendix_supporting_direction': {'dto1_analysis', 'baseline_reference_dir'},
        'appendix_assessment_difference': {'dto1_analysis'},
        'baseline_reference_frequencies': {'baseline_reference_dir'},
        'baseline_reference_dotplot': {'baseline_reference_dir'},
        'baseline_reference_pooled_bars': {'baseline_reference_dir'},
    }
    parser = argparse.ArgumentParser(description=__doc__)
    for option, description in (
        ('dto1-analysis', 'Full Scenarios analysis root'),
        ('dto2-analysis', 'Stripped Scenarios analysis root'),
        ('dto3-analysis', 'Stated Welfare analysis root'),
        ('diplomacy-self-analysis', 'Diplomacy self-label analysis root'),
        ('coplayer-analysis', 'Diplomacy co-player analysis root'),
        ('diplomacy-kappa-dir', 'Directory containing Diplomacy fleiss_kappa_*.csv tables'),
        ('baseline-reference-dir', 'Baseline-reference root containing reports/'),
        ('annotation-root', 'Base for recorded relative annotation paths; required for supporting-direction annotations with relative paths'),
    ):
        parser.add_argument('--' + option, type=Path, help=description)
    parser.add_argument('--style-reference', type=Path,
                        help='Optional reference PDF to record in the Results provenance; not a numerical input.')
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='Asset root containing plots/, appendix/ and supporting/.')
    parser.add_argument('--only', choices=sorted(requirements), nargs='+',
                        help='Figure groups (default: selected paper figures). Appendix/baseline layouts also require the Results inputs for their shared tables.')
    args = parser.parse_args(argv)
    selected = args.only or [name for name in PAPER_FIGURES if name != 'baseline_reference_frequencies']

    def needed(name):
        return requirements[name] | (needed(prerequisites[name][0]) if name in prerequisites else set())

    required = set().union(*(needed(name) for name in selected))
    for key in required:
        path = getattr(args, key)
        if path is None:
            parser.error(f'Missing --{key.replace("_", "-")} for the selected figures and their prerequisites.')
    for key in sorted(set().union(*requirements.values()) | {'annotation_root', 'style_reference'}):
        path = getattr(args, key)
        if path is not None:
            path = path.resolve()
            if not (path.is_file() if key == 'style_reference' else path.is_dir()):
                parser.error(f'Input path does not exist: {path}')
            setattr(args, key, path)
    dto_analyses = (args.dto1_analysis, args.dto2_analysis, args.dto3_analysis)
    for (_, dataset_id), analysis in zip(DTO_DATASETS, dto_analyses):
        if analysis is not None:
            source = analysis / 'run_output_data/aggregated_data.csv'
            identities = pd.read_csv(source, usecols=['dataset_id']).dataset_id
            if identities.isna().any() or set(identities) != {dataset_id}:
                parser.error(f'Expected {dataset_id} metadata in {source}')
    asset_root = args.out_dir.resolve()
    if asset_root in {REPO_ROOT / 'paper_assets/plots', REPO_ROOT / 'paper_assets/appendix'}:
        parser.error('--out-dir must be the asset root, not plots/ or appendix/.')

    figures = {
        'pop_avg_combined': lambda out: pop_avg_combined(out, args.dto2_analysis / 'glms', args.diplomacy_self_analysis / 'glms'),
        'pop_avg_panels': lambda out: pop_avg_panels(out, args.dto2_analysis / 'glms', args.diplomacy_self_analysis / 'glms'),
        'accuracy_decomposition': lambda out: accuracy_decomposition(out, args.coplayer_analysis / 'glms'),
        'fleiss_kappa': partial(fleiss_kappa, diplomacy_data_dir=args.diplomacy_kappa_dir),
        'scenarios_fleiss_kappa': partial(scenarios_fleiss_kappa, dto_analyses=dto_analyses),
        'results_alternatives': partial(results_alternatives, dto_analyses=dto_analyses,
                                        dip=args.diplomacy_self_analysis, baseline_dir=args.baseline_reference_dir,
                                        style_reference=args.style_reference),
        'appendix_grids': partial(appendix_grids, dto1=args.dto1_analysis),
        'appendix_ground_truth': partial(appendix_ground_truth, dto1=args.dto1_analysis),
        'appendix_supporting_direction': partial(appendix_additional_heatmaps, kind='supporting_direction',
                                                 dto1=args.dto1_analysis, baseline=args.baseline_reference_dir,
                                                 annotation_root=args.annotation_root),
        'appendix_assessment_difference': partial(appendix_additional_heatmaps, kind='assessment_difference', dto1=args.dto1_analysis),
        'baseline_reference_frequencies': partial(baseline_reference_frequencies, baseline_dir=args.baseline_reference_dir),
        'baseline_reference_dotplot': partial(baseline_reference_dotplot, baseline_dir=args.baseline_reference_dir),
        'baseline_reference_pooled_bars': partial(baseline_reference_pooled_bars, baseline_dir=args.baseline_reference_dir),
    }
    completed = set()
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def selection(name):
        keys = needed(name) | {'style_reference'}
        if name == 'appendix_supporting_direction':
            keys |= {'annotation_root'}
        return {key: str(getattr(args, key)) for key in sorted(keys) if getattr(args, key) is not None}

    def cache_matches(bundle, name, marker):
        record_path = bundle / f'{name}_generation.json'
        if not record_path.is_file() or not (bundle / marker).is_file():
            return False
        record = json.loads(record_path.read_text())
        if record['selection'] != selection(name) or record['code_sha256'] != code_hash:
            return False
        # Source manifests verify numerical inputs; output hashes also protect
        # the shared tables read by downstream renderers.
        for path, digest in record['files_sha256'].items():
            path = Path(path)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                return False
        return True

    def generate(name):
        if name in completed:
            return
        bundle = asset_root / 'supporting' / ('results' if name in RESULTS_FIGURE_GROUPS else name)
        bundle.mkdir(parents=True, exist_ok=True)
        if name in prerequisites:
            prerequisite, marker = prerequisites[name]
            if prerequisite not in completed and not cache_matches(bundle, prerequisite, marker):
                generate(prerequisite)
        print(f'{name}:')
        figures[name](str(bundle))
        _publish_figures(asset_root, bundle, name)
        files = {}
        # The prerequisite renderers already record the inputs they actually read.
        markers = {'results_alternatives': 'input_manifest.json',
                   'appendix_grids': 'appendix/grid_manifest.json',
                   'baseline_reference_dotplot': 'baseline_reference_dotplot_manifest.json'}
        if name in markers:
            manifest = json.loads((bundle / markers[name]).read_text())
            for filename, value in manifest.get('inputs', manifest.get('inputs_sha256', {})).items():
                files[filename] = value['sha256'] if isinstance(value, dict) else value
            for path in [bundle / markers[name], *bundle.rglob('*.csv')]:
                files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        command = ['python', '-m', 'scripts.generate_paper_figures', '--only', name,
                   '--out-dir', str(asset_root)]
        for key, value in selection(name).items():
            command.extend(['--' + key.replace('_', '-'), value])
        (bundle / f'{name}_generation.json').write_text(json.dumps({
            'selection': selection(name), 'code_sha256': code_hash,
            'files_sha256': files, 'regeneration_command': shlex.join(command),
        }, indent=2) + '\n')
        (bundle / f'{name}_command.txt').write_text(shlex.join(command) + '\n')
        completed.add(name)

    for name in selected:
        generate(name)


if __name__ == '__main__':
    main()
