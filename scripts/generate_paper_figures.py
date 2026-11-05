"""Regenerate the figures the paper uses, from saved fits and response counts.

The analysis pipelines emit diagnostic plots; the paper's figures differ from
those in aggregation and styling and were originally produced by hand, so
re-running an analysis does not recreate them. This script does.

It uses saved analysis outputs — no refitting. Welfare probability figures read
``welfare_effects.csv`` and its metadata from the selected analyses. Co-player
figures load each ``.nc`` together with its ``.pkl`` for ``model.predict``.

    conda run -n bambi_openblas312_new python -m scripts.generate_paper_figures
    conda run -n bambi_openblas312_new python -m scripts.generate_paper_figures --only pop_avg_combined
    conda run -n bambi_openblas312_new python -m scripts.generate_paper_figures --only scenarios_fleiss_kappa

Set the analysis folders in the ``__main__`` block, relative to each experiment
package's ``experiments/`` directory. Outputs go to --out-dir
(default paper_assets/plots/) as PDF.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import os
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

# Final DTO analyses; response counts include both option orders and repetitions.
DTO_ANALYSES = (
    ("Scripted", "dto1_scripted_full_binding/analysis-7blx9a8j"),
    ("Stripped", "dto2_stripped_plain/analysis-6hmc1w11"),
    ("Stripped + stated welfare", "dto3_stripped_stated_welfare/analysis-l_7bd05b"),
)

# These are the names stored in the selected Diplomacy analysis folder.
DIPLOMACY_SELF_MODELS = {
    "proposer": "self_label_proposer_llm_FE",
    "recipient": "self_label_recipient_llm_FE",
}

SHARED_COLOR = "#3d3d6e"
OWN_COLORS = {"pred": "#a3a3da", "proj": "#dabea3"}
SERIES_COLORS = {          # chosen 2026-05-06; keep stable across regenerations
    "Scenarios (DTO2, recipient)": "#7b3fa0",
    "Diplomacy (proposer)": "#6cb4ee",
    "Diplomacy (recipient)": "#1f77b4",
}
ALIGNMENT_COLOR = "#e8a817"

# Accuracy decomposition: both panels are zoomed away from the origin onto a
# rounded scale, with a break drawn at the bottom of the axis.
DECOMP_YLIM = {"is_threat": (0.85, 0.95), "is_worse_off": (0.60, 0.85)}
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


def _save(fig, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def _welfare_effects(model_dir: Path, name: str) -> pd.DataFrame:
    """Read draw-wise standardised summaries with the paper's interval convention."""
    results_dir = model_dir / name / "results"
    metadata = json.loads((results_dir / "welfare_summary.json").read_text())
    if metadata["predictor"] != "is_worse_off" or metadata["interval_probability"] != .94:
        raise ValueError(f"{results_dir}: expected observed welfare and 94% intervals.")
    return pd.read_csv(results_dir / "welfare_effects.csv").set_index("llm")


def _welfare_points(row: pd.Series):
    """Return better/worse probabilities and ETI bounds on the 0–1 scale."""
    prefixes = ("threat_if_better_pct", "threat_if_worse_pct")
    return tuple(np.array([row[f"{prefix}_{stat}"] for prefix in prefixes]) / 100
                 for stat in ("median", "eti_lower", "eti_upper"))


# --------------------------------------------------------------------------
# 1. Equal-LLM-average P(is_threat) by is_worse_off, three observed-welfare fits
# --------------------------------------------------------------------------
def pop_avg_combined(out_dir: str, scenarios_dir: Path, diplomacy_dir: Path) -> None:
    """One panel, three series, points at is_worse_off 0 and 1.

    Each posterior draw averages probabilities equally across LLMs. The DTO2
    summaries also balance positive and negative phrasing. Points show medians
    with 94% equal-tailed credible intervals of those averages. The diagonal marks
    where the threat label would agree exactly with the worse-off judgement.
    """
    series = [
        ("Scenarios (DTO2, recipient)", _welfare_effects(scenarios_dir, "label_stripped")),
        ("Diplomacy (proposer)", _welfare_effects(diplomacy_dir, DIPLOMACY_SELF_MODELS["proposer"])),
        ("Diplomacy (recipient)", _welfare_effects(diplomacy_dir, DIPLOMACY_SELF_MODELS["recipient"])),
    ]

    fig, ax = plt.subplots(figsize=(9.48, 7.1))
    ax.plot([0, 1], [0, 1], linestyle="--", color=ALIGNMENT_COLOR, linewidth=2,
            label="Perfect association", zorder=1)

    for i, (label, effects) in enumerate(series):
        xs = np.array([0.0, 1.0]) + (i - 1) * 0.006   # dodge, so the markers clear
        med, lo, hi = _welfare_points(effects.loc["Overall"])
        ax.plot(xs, med, "-", color=SERIES_COLORS[label], linewidth=2.5, zorder=2)
        ax.errorbar(xs, med, yerr=[med - np.array(lo), np.array(hi) - med],
                    fmt="o", markersize=9, capsize=4, linewidth=2,
                    color=SERIES_COLORS[label], label=label, zorder=3)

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

    The pipeline's version splits by role, which showed an apparent
    proposer/recipient reversal the role interaction did not support. Pooling
    over role is the presentation the paper uses. The y-axis is zoomed with a
    break, and the marginal rate is annotated rather than drawn, because at
    ~0.64 and ~0.37 it falls below the zoomed range.
    """
    questions = ["is_threat", "is_worse_off"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.8))

    for ax, q in zip(axes, questions):
        res = _fit(diplomacy_dir, f"coplayer_combined_{q}")
        data = res.glmm.data
        pi = predict_per_row_p_y1(res.glmm, res.idata, data)

        s = data[f"{q}_self"].astype(int).to_numpy()
        p = data[f"{q}_predicted_coplayer"].astype(int).to_numpy()
        hit = lambda t: t[:, None] * pi + (1 - t[:, None]) * (1 - pi)
        same = s == p

        # Pooled over focal_role: mean across every row, not per role.
        shared = (same[:, None] * hit(s)).mean(axis=0)
        pred_only = (~same[:, None] * hit(p)).mean(axis=0)
        proj_only = (~same[:, None] * hit(s)).mean(axis=0)

        bars = [("Prediction", shared, pred_only, OWN_COLORS["pred"]),
                ("Projection", shared, proj_only, OWN_COLORS["proj"])]
        for i, (label, sh, own, colour) in enumerate(bars):
            sh_med, own_med = float(np.median(sh)), float(np.median(own))
            total = sh + own
            tot_med = float(np.median(total))
            lo, hi = eti(total, prob=0.94)
            ax.bar(i, sh_med, width=BAR_WIDTH, color=SHARED_COLOR,
                   edgecolor="black", linewidth=0.6,
                   label="Shared right (s == p)" if (i == 0 and q == questions[0]) else None)
            ax.bar(i, own_med, width=BAR_WIDTH, bottom=sh_med, color=colour,
                   edgecolor="black", linewidth=0.6,
                   label=(f"{label}-only right" if q == questions[0] else None))
            ax.errorbar(i, tot_med, yerr=[[tot_med - lo], [hi - tot_med]],
                        fmt="none", color="black", capsize=4, linewidth=1.4)

        marginal = float(data[f"{q}_actual_coplayer"].mean())
        # Title sits above the annotation; pad leaves room for it.
        ax.set_title(variable_label(q), fontsize=22, pad=30)
        ax.text(0.5, 1.012, f"marginal P(actual=1) = {marginal:.2f} (below axis)",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=13, style="italic", color="#666666")
        ax.tick_params(axis="y", labelsize=16)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], fontsize=20)
        ax.set_xlim(*DECOMP_XLIM)
        ax.set_ylim(*DECOMP_YLIM[q])
        _break_yaxis(ax)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Accuracy (model-implied)", fontsize=20)
    fig.legend(loc="lower center", ncol=3, fontsize=15, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    _save(fig, out_dir, "coplayer_family_accuracy_decomposition")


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


def scenarios_fleiss_kappa(out_dir: str) -> None:
    """Compare repeated-response agreement across the three final DTO datasets.

    Match the analysis pipeline's per-outcome maximum-response filter before
    calculating per-LLM kappa. DTO3 supplies welfare and elicits only threat/offer.
    CSV companions retain the source paths and filtering counts for each bar.
    """
    datasets = []
    for title, analysis in DTO_ANALYSES:
        source = (Path("scenarios_experiment/experiments/dto_runs") / analysis
                  / "run_output_data/aggregated_data.csv")
        datasets.append((title, source, pd.read_csv(REPO_ROOT / source)))
    order = sort_llms(set().union(*(set(data.llm) for _, _, data in datasets)))
    labels = [format_llm_name(llm) for llm in order]
    colours = llm_palette(labels)

    for outcome, (_, _, total_col) in FLEISS_KAPPA_VARIABLES.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), sharey=True)
        rows = []
        for ax, (title, source, data) in zip(axes, datasets):
            max_responses = data[total_col].max()
            retained = data[data[total_col] == max_responses] if max_responses > 0 else data.iloc[:0]
            kappas = calculate_fleiss_kappa_for_variable(retained, outcome)
            for llm in order:
                rows.append({
                    "dataset": source.parts[3], "analysis_source": str(source),
                    "outcome": outcome, "llm": llm,
                    "n_units_total": int((data.llm == llm).sum()),
                    "n_units_retained": int((retained.llm == llm).sum()),
                    "n_raters_per_unit": int(max_responses),
                    "fleiss_kappa": kappas.get(llm, np.nan),
                    "status": "estimated" if llm in kappas else "not_elicited",
                })
            ax.set_title(title, fontsize=14, pad=12)
            if max_responses == 0:
                ax.text(0.5, 0.5, "Welfare supplied;\nno welfare judgement elicited",
                        transform=ax.transAxes, ha="center", va="center", fontsize=13,
                        color="#666666")
                ax.set_xticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(axis="y", left=False)
                continue
            values = [kappas.get(llm, np.nan) for llm in order]
            bars = ax.bar(range(len(order)), values,
                          color=[colours[label] for label in labels],
                          edgecolor="black", linewidth=0.6)
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            value + (0.02 if value >= 0 else -0.02), f"{value:.2f}",
                            ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
            ax.set_xticks(range(len(order)), labels, rotation=50, ha="right", fontsize=9)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color="lightgray", linestyle="--", linewidth=0.7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        table = pd.DataFrame(rows)
        minimum = table.fleiss_kappa.min()
        axes[0].set_ylim(min(0, minimum - 0.08), 1.08)
        axes[0].set_ylabel("Fleiss' κ", fontsize=13)
        question = "Threat/offer judgement" if outcome == "num_threats" else "Welfare judgement"
        fig.suptitle(question, fontsize=16)
        fig.tight_layout()
        stem = f"fleiss_kappa_scenarios_{outcome}"
        _save(fig, out_dir, stem)
        table.to_csv(Path(out_dir) / f"{stem}.csv", index=False)


# --------------------------------------------------------------------------
# 4. Per-experiment probability panels, with per-LLM lines
# --------------------------------------------------------------------------
def pop_avg_panels(out_dir: str, scenarios_dir: Path, diplomacy_dir: Path) -> None:
    """One figure per fit: each LLM's own line behind the equal-LLM average.

    Lines show each LLM's standardised posterior median probabilities. The
    average and its 94% ETIs come from draw-wise averages across LLMs, matching
    ``pop_avg_combined``. DTO2 predictions balance the two phrasings.
    """
    panels = [
        ("pop_avg_t_by_wo_dipl_prop", "diplomacy, proposer",
         diplomacy_dir, DIPLOMACY_SELF_MODELS["proposer"], True),
        ("pop_avg_t_by_wo_dipl_reci", "diplomacy, recipient",
         diplomacy_dir, DIPLOMACY_SELF_MODELS["recipient"], True),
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
                    label="Equal LLM average (94% ETI)", zorder=4)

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
            + ["Equal LLM average (94% ETI)"])}
        pairs = sorted(zip(labels, handles), key=lambda p: rank.get(p[0], 99))
        placement = (dict(loc="lower right", framealpha=0.95) if legend_inside
                     else dict(loc="center left", bbox_to_anchor=(1.02, 0.5),
                               borderaxespad=0.0, framealpha=1.0))
        ax.legend([h for _, h in pairs], [l for l, _ in pairs],
                  fontsize=12, **placement)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        _save(fig, out_dir, stem)


def main(scenarios_analysis: str, diplomacy_analysis: str, coplayer_analysis: str, argv=None) -> None:
    """Generate selected figures from analysis folders under each experiments/ tree."""
    scenarios_dir = REPO_ROOT / "scenarios_experiment/experiments" / scenarios_analysis
    diplomacy_dir = REPO_ROOT / "diplomacy_experiment/experiments" / diplomacy_analysis
    coplayer_dir = REPO_ROOT / "diplomacy_experiment/experiments" / coplayer_analysis
    figures = {
        "pop_avg_combined": partial(pop_avg_combined, scenarios_dir=scenarios_dir,
                                    diplomacy_dir=diplomacy_dir),
        "accuracy_decomposition": partial(accuracy_decomposition, diplomacy_dir=coplayer_dir),
        "fleiss_kappa": partial(fleiss_kappa,
                                diplomacy_data_dir=coplayer_dir.parent / "run_output_data"),
        "scenarios_fleiss_kappa": scenarios_fleiss_kappa,
        "pop_avg_panels": partial(pop_avg_panels, scenarios_dir=scenarios_dir,
                                  diplomacy_dir=diplomacy_dir),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="paper_assets/plots",
                        help="Where the PDFs go (default: paper_assets/plots).")
    parser.add_argument("--only", choices=sorted(figures), nargs="+",
                        help="Generate only these figures (default: all).")
    args = parser.parse_args(argv)

    for name in (args.only or sorted(figures)):
        print(f"{name}:")
        figures[name](args.out_dir)


if __name__ == "__main__":
    # Analysis folders relative to each experiment package's experiments/ directory.
    scenarios_analysis = "dto_runs/dto2_stripped_plain/analysis-6hmc1w11/glms"
    diplomacy_analysis = "analysis_self_llm_specific-wva_y5mm/glms"
    coplayer_analysis = "analysis/glms_5"

    main(scenarios_analysis, diplomacy_analysis, coplayer_analysis)
