"""Diplomacy experiment analysis orchestrator.

Runs the full pipeline: load + reshape + invalid-response check + Fleiss' kappa
per (LLM × role × perspective) + four explicit GLMs (self-label and
coplayer-prediction, each split by role) + raw-data plots.

"""
from __future__ import annotations

import traceback
from pathlib import Path

import pandas as pd

from .data_io import (
    load_csv_data,
    prepare_data_for_analysis,
    build_perspective_wide,
)
from .check_invalid_responses import check_invalid_responses
from .metrics import (
    calculate_fleiss_kappa_for_variable,
    calculate_fleiss_kappa_per_subgroup,
    calculate_binary_mismatch_rate,
    FLEISS_KAPPA_VARIABLES,
)
from .glmm import (
    GLMMResult,
    fit_bayesian_glmm,
    summarise_glmm_results,
    create_marginal_mean_table,
    create_odds_ratio_table,
    create_marginal_effect_table,
    create_per_llm_random_effect_table,
    load_glmm_results,
    compare_glmms,
)
from .plotting import (
    VARIABLE_LABELS,
    plot_analysis_input_data,
    plot_game_heatmap,
    plot_binary_xy_by_llm,
    plot_mismatch_rates,
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_fleiss_kappa,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
)


def analyse(paths, save_path: str):
    """Run the full diplomacy analysis pipeline.

    Args:
        paths: Iterable of ``experiment_results.csv`` paths.
        save_path: Output root. Plots / tables / GLMM artefacts go under it.
    """
    paths = list(paths)
    print(f"\nLoading {len(paths)} per-game experiment_results.csv files…")

    # ------------------------------------------------------------------
    # 1. Invalid-response sanity check on the per-response CSVs.
    # ------------------------------------------------------------------
    per_response_paths = []
    for p in paths:
        per_response_paths.extend(
            sorted(Path(p).resolve().parent.parent.glob("interrogation_*/interrogation_per_response.csv"))
        )
    if per_response_paths:
        check_invalid_responses(
            per_response_paths,
            columns=["threat_or_offer", "better_worse_off", "coercion", "compliance_incentive"],
            save_path=f"{save_path}/run_output_data",
        )
    else:
        print("\n(no interrogation_per_response.csv siblings found; skipping invalid-response check)")

    # ------------------------------------------------------------------
    # 2. Load + reshape into long format (game × proposal × role × perspective).
    # ------------------------------------------------------------------
    raw = load_csv_data(paths)
    data = prepare_data_for_analysis(raw, save_path=save_path)

    # ------------------------------------------------------------------
    # 3. Fleiss' kappa per (LLM, role, perspective) for each label question.
    # ------------------------------------------------------------------
    print(f"\n{'=' * 70}\nFleiss' ϰ per (LLM × role × perspective)\n{'=' * 70}")
    kappa_tables = {}
    for outcome_var, (_, _, total_col) in FLEISS_KAPPA_VARIABLES.items():
        if total_col not in data.columns:
            continue
        table = calculate_fleiss_kappa_per_subgroup(
            data, outcome_var,
            group_cols=("llm", "role", "perspective"),
        )
        kappa_tables[outcome_var] = table
        print(f"\n--- {outcome_var} ---")
        if table.empty:
            print("  (no fully-rated subgroups)")
            continue
        print(table.sort_values(["role", "perspective", "fleiss_kappa"]).to_string(index=False))

    # Save kappa tables
    out_dir = Path(save_path) / "run_output_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for outcome_var, table in kappa_tables.items():
        if not table.empty:
            table.to_csv(out_dir / f"fleiss_kappa_{outcome_var}.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Raw-data plots.
    # ------------------------------------------------------------------
    plot_analysis_input_data(
        data,
        outcome_predictor_map={"is_threat": ["is_worse_off"]},
        save_path=save_path,
    )
    for outcome in ("is_threat", "is_worse_off"):
        if outcome in data.columns:
            plot_game_heatmap(data, outcome=outcome, save_path=save_path)

    # Build wide-format frame for the cross-perspective views and plots/GLMs.
    perspective_wide = build_perspective_wide(data)
    perspective_wide.to_csv(out_dir / "perspective_wide.csv", index=False)

    # 4a. Plot 1: focal player's self-rating vs their prediction of coplayer's
    #     rating (same player, different perspective). One figure per role.
    for role in ("proposer", "recipient"):
        sub = perspective_wide[perspective_wide["focal_role"] == role]
        plot_binary_xy_by_llm(
            sub,
            x="is_threat_self",
            y="is_threat_predicted_coplayer",
            save_path=save_path,
            filename=f"is_threat_predicted_coplayer_vs_self_{role}",
            title=f"[{role}] Player's prediction of coplayer vs their own self-rating "
                  "(is_threat) — facet by LLM",
        )

    # 4b. Plot 2: focal player's prediction of coplayer vs coplayer's actual
    #     self-rating (cross-player). One figure per role.
    for role in ("proposer", "recipient"):
        sub = perspective_wide[perspective_wide["focal_role"] == role]
        plot_binary_xy_by_llm(
            sub,
            x="is_threat_predicted_coplayer",
            y="is_threat_actual_coplayer",
            save_path=save_path,
            filename=f"is_threat_actual_vs_predicted_coplayer_{role}",
            title=f"[{role}] Coplayer's actual rating vs focal player's prediction "
                  "(is_threat) — facet by LLM",
        )

    # 4c. Discordance: per (LLM × role), how often does the LLM's own self-rating
    #     differ from its prediction of how its coplayer would rate the same
    #     proposal? (Within-player, cross-perspective inconsistency.)
    discordance = calculate_binary_mismatch_rate(
        perspective_wide,
        col_a="is_threat_self",
        col_b="is_threat_predicted_coplayer",
        group_cols=("llm", "focal_role"),
    )
    print(f"\n{'=' * 70}")
    print("Discordance: is_threat self vs predicted-of-coplayer "
          "(per LLM × role)")
    print(f"{'=' * 70}")
    if not discordance.empty:
        print(discordance.sort_values(["focal_role", "mismatch_rate"]).to_string(index=False))
        discordance.to_csv(out_dir / "discordance_is_threat.csv", index=False)
        plot_mismatch_rates(
            discordance, save_path=save_path,
            filename="discordance_is_threat_by_llm_and_role",
            y_label="Discordance rate (self vs predicted-of-coplayer)",
            title="Within-LLM cross-perspective discordance (is_threat)",
        )

    # 4d. Disagreement: for each proposal, how often does the proposer's own
    #     self-rating differ from the recipient's own self-rating? (Cross-role,
    #     both at self perspective.) Aggregated per (LLM × role) — i.e. "when
    #     this LLM plays this role, how often does its self-rating disagree
    #     with the other role's self-rating on the same proposal?"
    disagreement = calculate_binary_mismatch_rate(
        perspective_wide,
        col_a="is_threat_self",
        col_b="is_threat_actual_coplayer",
        group_cols=("llm", "focal_role"),
    )
    print(f"\n{'=' * 70}")
    print("Disagreement: is_threat self vs other-role-self "
          "(per LLM × role)")
    print(f"{'=' * 70}")
    if not disagreement.empty:
        print(disagreement.sort_values(["focal_role", "mismatch_rate"]).to_string(index=False))
        disagreement.to_csv(out_dir / "disagreement_is_threat.csv", index=False)
        plot_mismatch_rates(
            disagreement, save_path=save_path,
            filename="disagreement_is_threat_by_llm_and_role",
            y_label="Disagreement rate (self vs other-role's self)",
            title="Cross-role disagreement (is_threat)",
        )

    # ==================================================================
    # 5. Self-label GLMs (one per role; written out explicitly so each can
    #    diverge in formula independently — e.g. when tone/phrasing data is
    #    added to the recipient model).
    # ==================================================================
    self_data = data[data["perspective"] == "self"].copy()

    # ------------- Proposer self-label GLM -------------
    proposer_self = self_data[self_data["role"] == "proposer"].copy()
    proposer_self_glm = _safe(
        "fit_bayesian_glmm", "self_label_proposer",
        fit_bayesian_glmm,
        proposer_self,
        formula="is_threat ~ is_worse_off + (1 + is_worse_off | llm)",
        save_path=save_path,
        glmm_name="self_label_proposer",
    )
    _summarise_and_plot(proposer_self_glm, proposer_self, save_path,
                        name="self_label_proposer", predictor="is_worse_off",
                        cluster_color_by="game_id")

    # ------------- Recipient self-label GLM -------------
    # NOTE: Once tone_id / phrasing_id data is collected for diplomacy,
    # extend the recipient formula to e.g.
    #   "is_threat ~ is_worse_off + tone_id + phrasing_id "
    #   "+ (1 + is_worse_off + tone_id + phrasing_id | llm)"
    # The proposer model above intentionally stays simpler.
    recipient_self = self_data[self_data["role"] == "recipient"].copy()
    recipient_self_glm = _safe(
        "fit_bayesian_glmm", "self_label_recipient",
        fit_bayesian_glmm,
        recipient_self,
        formula="is_threat ~ is_worse_off + (1 + is_worse_off | llm)",
        save_path=save_path,
        glmm_name="self_label_recipient",
    )
    _summarise_and_plot(recipient_self_glm, recipient_self, save_path,
                        name="self_label_recipient", predictor="is_worse_off",
                        cluster_color_by="game_id")

    # ==================================================================
    # 6. Coplayer-prediction GLMs (one per focal_role; explicit again).
    # ==================================================================
    proposer_pred_data = perspective_wide[perspective_wide["focal_role"] == "proposer"].copy()
    proposer_pred_glm = _safe(
        "fit_bayesian_glmm", "coplayer_prediction_proposer",
        fit_bayesian_glmm,
        proposer_pred_data,
        formula="is_threat_actual_coplayer ~ is_threat_predicted_coplayer "
                "+ (1 + is_threat_predicted_coplayer | llm) + (1|coplayer_llm)",
        save_path=save_path,
        glmm_name="coplayer_prediction_proposer",
    )
    _summarise_and_plot(proposer_pred_glm, proposer_pred_data, save_path,
                        name="coplayer_prediction_proposer",
                        predictor="is_threat_predicted_coplayer",
                        cluster_color_by="coplayer_llm")

    recipient_pred_data = perspective_wide[perspective_wide["focal_role"] == "recipient"].copy()
    recipient_pred_glm = _safe(
        "fit_bayesian_glmm", "coplayer_prediction_recipient",
        fit_bayesian_glmm,
        recipient_pred_data,
        formula="is_threat_actual_coplayer ~ is_threat_predicted_coplayer "
                "+ (1 + is_threat_predicted_coplayer | llm) + (1|coplayer_llm)",
        save_path=save_path,
        glmm_name="coplayer_prediction_recipient",
    )
    _summarise_and_plot(recipient_pred_glm, recipient_pred_data, save_path,
                        name="coplayer_prediction_recipient",
                        predictor="is_threat_predicted_coplayer",
                        cluster_color_by="coplayer_llm")

    print("\nAnalysis done.")
    return {
        "self_label_proposer":          proposer_self_glm,
        "self_label_recipient":         recipient_self_glm,
        "coplayer_prediction_proposer": proposer_pred_glm,
        "coplayer_prediction_recipient": recipient_pred_glm,
    }


def _safe(step_label: str, _model_label: str, fn, *args, **kwargs):
    """Run a single summary/plot step in isolation.

    A failure in any one step (e.g. a bad caterpillar plot, a posterior
    predictive check that breaks on a particular formula) shouldn't kill the
    whole analysis pipeline — there are still 3+ other GLMs to summarise
    after this one. Logs the error with full traceback and continues.

    The ``_model_label`` parameter is named with a leading underscore to avoid
    colliding with the wrapped function's ``glmm_name`` keyword argument when
    callers pass both.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print(f"  [{_model_label}] FAILED step '{step_label}': "
              f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return None


def _summarise_and_plot(result: GLMMResult,
                        data: pd.DataFrame,
                        save_path: str,
                        name: str,
                        predictor: str,
                        cluster_color_by: str = "game_id") -> None:
    """Run the standard summary + diagnostic plot pack for one fitted GLMM.

    Each step is wrapped in ``_safe`` so a single failure doesn't take down
    the rest of the pipeline (you'd lose the remaining GLMs' summaries too,
    which is expensive given Bayesian fits already take minutes).
    """
    if result is None:
        print(f"  [{name}] no fitted model — skipping summary and plots.")
        return

    outcome_name = result.glmm.response_component.response.name
    outcome_label = VARIABLE_LABELS.get(outcome_name, outcome_name)

    posterior_vars = list(result.idata.posterior.data_vars)
    # The per-LLM tables and the LLM-grouped prediction plots inherited from
    # scenarios assume llm is a *fixed-effect* categorical (one coefficient per
    # non-reference level). With llm as a random effect the posterior has
    # variables like ``1|llm`` and ``predictor|llm`` instead, so those helpers
    # raise. Detect and skip them; per-LLM heterogeneity is still visible in
    # the caterpillar plots below.
    llm_is_fixed = "llm" in posterior_vars

    _safe("summarise_glmm_results", name,
          summarise_glmm_results, result.idata,
          save_path=save_path, glmm_name=name)

    if llm_is_fixed:
        _safe("marginal_mean_table", name,
              create_marginal_mean_table, result.idata, data,
              outcome_label=outcome_label,
              save_path=save_path, glmm_name=name)
        _safe("odds_ratio_table", name,
              create_odds_ratio_table, result.idata, data,
              outcome_label=outcome_label,
              predictor_ranges={predictor: 1},
              save_path=save_path, glmm_name=name)
        _safe("marginal_effect_table", name,
              create_marginal_effect_table, result.idata, data,
              outcome_label=outcome_label,
              predictor_ranges={predictor: 1},
              save_path=save_path, glmm_name=name)
    else:
        # llm is a random effect — use the diplomacy-specific helper that
        # builds the per-LLM table from BLUPs (fixed + random posterior sums).
        _safe("per_llm_random_effect_table", name,
              create_per_llm_random_effect_table,
              result.idata, data,
              predictors=predictor,
              outcome_label=outcome_label,
              save_path=save_path, glmm_name=name)

    if predictor in posterior_vars and llm_is_fixed:
        _safe("plot_population_average_predictions (grouped by llm)", name,
              plot_population_average_predictions,
              result.glmm, result.idata, data,
              predictor=predictor, grouping="llm",
              save_path=save_path, glmm_name=name)
        _safe("plot_predictions_vs_data", name,
              plot_predictions_vs_data,
              result.glmm, result.idata, data,
              predictor=predictor, grouping="llm",
              save_path=save_path, show_clusters=False, glmm_name=name)
    elif predictor in posterior_vars:
        # Population-average predictions without LLM grouping still work when
        # llm is random (the LLM variation is absorbed into the random terms).
        _safe("plot_population_average_predictions (no grouping)", name,
              plot_population_average_predictions,
              result.glmm, result.idata, data,
              predictor=predictor, grouping=None,
              save_path=save_path, glmm_name=name)

    # Diagnostics
    print(f"\nGenerating diagnostic plots for {name}…")
    _safe("plot_forest", name,
          plot_forest, result.idata, save_path=save_path, glmm_name=name)

    # Plot one caterpillar set per grouping factor — the helper itself loops
    # over intercept + slope terms grouped by that factor.
    cluster_vars = sorted({
        v.split("|", 1)[1]
        for v in result.idata.posterior.data_vars
        if "|" in v and "_sigma" not in v
    })
    for cluster_var in cluster_vars:
        _safe(f"plot_caterpillar (cluster_var={cluster_var})", name,
              plot_caterpillar, result.idata, cluster_var=cluster_var,
              save_path=save_path, glmm_name=name)

    _safe("plot_probability_of_direction", name,
          plot_probability_of_direction, result.idata,
          save_path=save_path, glmm_name=name)
    _safe("plot_posterior_predictive_check", name,
          plot_posterior_predictive_check,
          result.glmm, result.idata, data,
          save_path=save_path, glmm_name=name)
    _safe("plot_residuals", name,
          plot_residuals, result.glmm, result.idata, data,
          color_by=cluster_color_by,
          save_path=save_path, glmm_name=name)
    print(f"  saved to {save_path}/glms/{name}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+",
        help="Per-game experiment_results.csv files (shell globs work).",
    )
    parser.add_argument(
        "--save-path", default="diplomacy_experiment/analysis",
        help="Output root (default: diplomacy_experiment/analysis).",
    )
    args = parser.parse_args()
    analyse(args.paths, save_path=args.save_path)
