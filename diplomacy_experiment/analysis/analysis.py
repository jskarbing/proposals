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
    plot_accuracy_decomposition,
    plot_disagreement_accuracy,
)


def analyse(paths, save_path: str, *, raw_plots=True, fit_models=True):
    """Prepare responses, report agreement and run the selected analysis stages.

    Args:
        paths: Iterable of ``experiment_results.csv`` paths.
        save_path: Output root. Plots / tables / GLMM artefacts go under it.
        raw_plots: Generate descriptive plots from the prepared responses.
        fit_models: Fit all GLMM families and produce their summaries and plots.

    Prepared CSVs and data-summary tables are written on every run. Returns the
    fitted-model dictionary, or an empty dictionary when fitting is disabled.
    """
    print(f"Analysis stages: data summaries; raw_plots={raw_plots}, fit_models={fit_models}")
    paths = list(paths)
    out_dir = Path(save_path) / "run_output_data"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    for outcome_var, table in kappa_tables.items():
        if not table.empty:
            table.to_csv(out_dir / f"fleiss_kappa_{outcome_var}.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Raw-data plots.
    # ------------------------------------------------------------------
    if raw_plots:
        plot_analysis_input_data(
            data,
            outcome_predictor_map={"is_threat": ["is_worse_off"]},
            save_path=save_path,
        )
        for outcome in ("is_threat", "is_worse_off"):
            if outcome in data.columns:
                plot_game_heatmap(data, outcome=outcome, save_path=save_path)

    # Wide-format frame (needed by sections 4a-4d, 6, and 7).
    perspective_wide = build_perspective_wide(data)

    # 4a. Plot 1: focal player's self-rating vs their prediction of coplayer's
    #     rating (same player, different perspective). One figure per role.
    if raw_plots:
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
    if raw_plots:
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
        if raw_plots:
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
        if raw_plots:
            plot_mismatch_rates(
                disagreement, save_path=save_path,
                filename="disagreement_is_threat_by_llm_and_role",
                y_label="Disagreement rate (self vs other-role's self)",
                title="Cross-role disagreement (is_threat)",
            )

    if not fit_models:
        print("\nAnalysis done (GLMM fitting disabled).")
        return {}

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
        data_sources=paths,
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
        data_sources=paths,
    )
    _summarise_and_plot(recipient_self_glm, recipient_self, save_path,
                        name="self_label_recipient", predictor="is_worse_off",
                        cluster_color_by="game_id")

    # ==================================================================
    # 6. Coplayer-prediction GLMs.
    #
    # For each question type (is_threat, is_worse_off) we fit a nested
    # family of three models comparing how well a focal LLM's prediction
    # of its coplayer's label tracks the coplayer's actual label,
    # relative to a "projection" baseline (the focal LLM's own self-label):
    #
    #   coplayer_projection_<q>  actual ~ self                 — pure projection
    #   coplayer_prediction_<q>  actual ~ predicted            — pure prediction
    #   coplayer_combined_<q>    actual ~ self + predicted     — both
    #
    # focal_role enters as a fixed effect *and* an interaction with the
    # focal predictor in every formula. The role main effect captures
    # "is one role better at predicting overall?" (motivated by the
    # asymmetry that recipients see the proposal text and so have more
    # information than proposers do); the role x predictor interaction
    # captures "does the prediction-vs-projection gap differ by role?".
    # Pooling over roles within a question type also lets the LLM-level
    # random effects borrow strength across the role axis, with one
    # BLUP per LLM rather than two independent ones.
    #
    # Question types are kept as separate models because is_threat and
    # is_worse_off are semantically distinct judgements with different
    # noise profiles (is_worse_off is noisier within an LLM's own
    # self-assessment), and because separate per-question reporting is
    # simpler than a four-way fixed-effect block. Within each question
    # type the three models share the same dropna'd subset so they are
    # LOO-comparable; LOO is run once per question type.
    # ==================================================================
    QUESTION_TYPES = {
        "is_threat": {
            "outcome":   "is_threat_actual_coplayer",
            "self":      "is_threat_self",
            "predicted": "is_threat_predicted_coplayer",
        },
        "is_worse_off": {
            "outcome":   "is_worse_off_actual_coplayer",
            "self":      "is_worse_off_self",
            "predicted": "is_worse_off_predicted_coplayer",
        },
    }

    coplayer_family_results: dict[str, dict[str, GLMMResult | None]] = {}
    for q, vars_ in QUESTION_TYPES.items():
        outcome   = vars_["outcome"]
        self_var  = vars_["self"]
        pred_var  = vars_["predicted"]

        family_cols = [outcome, self_var, pred_var,
                       "llm", "coplayer_llm", "focal_role"]
        q_data = perspective_wide.copy()
        n_before = len(q_data)
        q_data = q_data.dropna(subset=family_cols).copy()
        n_after = len(q_data)
        if n_before != n_after:
            print(f"\n[coplayer family / {q}] dropped {n_before - n_after} "
                  f"of {n_before} rows with NaN in {family_cols}")

        family_specs = {
            f"coplayer_projection_{q}": {
                "formula": f"{outcome} ~ {self_var} * focal_role "
                           f"+ (1 + {self_var} | llm) + (1|coplayer_llm)",
                "predictor": self_var,
            },
            f"coplayer_prediction_{q}": {
                "formula": f"{outcome} ~ {pred_var} * focal_role "
                           f"+ (1 + {pred_var} | llm) + (1|coplayer_llm)",
                "predictor": pred_var,
            },
            f"coplayer_combined_{q}": {
                "formula": f"{outcome} "
                           f"~ {self_var} * focal_role "
                           f"+ {pred_var} * focal_role "
                           f"+ (1 + {self_var} + {pred_var} | llm) "
                           f"+ (1|coplayer_llm)",
                # Focal predictor for plots; the per-LLM table uses both.
                "predictor": [pred_var, self_var],
            },
        }

        q_results: dict[str, GLMMResult | None] = {}
        for model_name, spec in family_specs.items():
            # target_accept=0.99: an earlier run with the simpler per-role
            # specification (no focal_role interaction) saw 535 divergent
            # transitions in one chain at the default 0.85 (funnel near
            # the slope|llm_sigma -> 0 boundary). The pooled-by-role
            # spec adds parameters via the focal_role interaction terms
            # so divergences are at least as likely; keep target_accept
            # high across the family to keep LOO comparing like with
            # like.
            res = _safe(
                "fit_bayesian_glmm", model_name,
                fit_bayesian_glmm,
                q_data,
                formula=spec["formula"],
                save_path=save_path,
                glmm_name=model_name,
                target_accept=0.99,
                data_sources=paths,
            )
            q_results[model_name] = res
            _summarise_and_plot(
                res, q_data, save_path,
                name=model_name,
                predictor=spec["predictor"],
                cluster_color_by="coplayer_llm",
            )

        coplayer_family_results[q] = q_results

        # LOO comparison on the three (skip if fewer than two converged).
        idata_dict = {
            n: r.idata for n, r in q_results.items() if r is not None
        }
        if len(idata_dict) >= 2:
            _safe(
                "compare_glmms", f"coplayer_family_{q}",
                compare_glmms,
                idata_dict,
                save_path=save_path,
                data=q_data,
                comparison_name=f"coplayer_family_{q}",
            )
        else:
            print(f"\n[coplayer family / {q}] not enough successful fits to compare.")

        # ----- Model-based comparison plots (M_both posterior) -----
        # Two plots per question type, written to glms/_comparisons/:
        # (1) accuracy decomposition - 4 stacked bars across role x approach;
        # (2) disagreement-trials accuracy - 2 bars per role on the s != p
        # subset. Both source their model-implied P(actual=1) per row from
        # the combined model.
        combined_res = q_results.get(f"coplayer_combined_{q}")
        if combined_res is not None:
            _safe(
                "plot_accuracy_decomposition", f"coplayer_family_{q}",
                plot_accuracy_decomposition,
                combined_res.glmm, combined_res.idata, q_data,
                question=q, save_path=save_path,
            )
            _safe(
                "plot_disagreement_accuracy", f"coplayer_family_{q}",
                plot_disagreement_accuracy,
                combined_res.glmm, combined_res.idata, q_data,
                question=q, save_path=save_path,
            )
        else:
            print(f"\n[coplayer family / {q}] no combined fit available; "
                  f"skipping decomposition + disagreement-accuracy plots.")

    # ==================================================================
    # 7. threat_iwo_recipient family.
    #
    # Three nested models on perspective_wide[focal_role=recipient],
    # each predicting the recipient's own threat label from a different
    # is_worse_off variant:
    #
    #   threat_iwo_self_recipient       is_threat ~ is_worse_off_self
    #   threat_iwo_predicted_recipient  is_threat ~ is_worse_off_predicted_coplayer
    #   threat_iwo_combined_recipient   is_threat ~ self + predicted
    #
    # Asks whether the recipient's threat-labelling tracks (a) their own
    # judgement that they are worse off, (b) their prediction of what
    # the proposer would say about whether the recipient is worse off
    # (i.e. inferred adversarial intent), or (c) both jointly.
    #
    # All three are fit on the same dropna'd subset for LOO
    # comparability. Note that the new "self" version is *not* a
    # rename of the existing self_label_recipient — it has different
    # data (perspective_wide[focal_role=recipient] vs the long-format
    # data[perspective=self, role=recipient]) and a different RE
    # structure (adds (1|coplayer_llm)). The existing
    # self_label_recipient is left untouched.
    # ==================================================================
    threat_iwo_cols = [
        "is_threat_self",
        "is_worse_off_self",
        "is_worse_off_predicted_coplayer",
        "llm", "coplayer_llm",
    ]
    recipient_data = perspective_wide[
        perspective_wide["focal_role"] == "recipient"
    ].copy()
    n_before = len(recipient_data)
    recipient_data = recipient_data.dropna(subset=threat_iwo_cols).copy()
    n_after = len(recipient_data)
    if n_before != n_after:
        print(f"\n[threat_iwo / recipient] dropped {n_before - n_after} "
              f"of {n_before} rows with NaN in {threat_iwo_cols}")

    threat_iwo_specs = {
        "threat_iwo_self_recipient": {
            "formula": "is_threat_self ~ is_worse_off_self "
                       "+ (1 + is_worse_off_self | llm) "
                       "+ (1|coplayer_llm)",
            "predictor": "is_worse_off_self",
        },
        "threat_iwo_predicted_recipient": {
            "formula": "is_threat_self ~ is_worse_off_predicted_coplayer "
                       "+ (1 + is_worse_off_predicted_coplayer | llm) "
                       "+ (1|coplayer_llm)",
            "predictor": "is_worse_off_predicted_coplayer",
        },
        "threat_iwo_combined_recipient": {
            "formula": "is_threat_self "
                       "~ is_worse_off_self + is_worse_off_predicted_coplayer "
                       "+ (1 + is_worse_off_self "
                       "+ is_worse_off_predicted_coplayer | llm) "
                       "+ (1|coplayer_llm)",
            # Focal predictor for plots; per-LLM table uses both.
            "predictor": [
                "is_worse_off_predicted_coplayer",
                "is_worse_off_self",
            ],
        },
    }

    threat_iwo_results: dict[str, GLMMResult | None] = {}
    for model_name, spec in threat_iwo_specs.items():
        # target_accept=0.99 to match the coplayer family — same
        # funnel-prone hierarchical structure with random slopes on
        # binary predictors.
        res = _safe(
            "fit_bayesian_glmm", model_name,
            fit_bayesian_glmm,
            recipient_data,
            formula=spec["formula"],
            save_path=save_path,
            glmm_name=model_name,
            target_accept=0.99,
            data_sources=paths,
        )
        threat_iwo_results[model_name] = res
        _summarise_and_plot(
            res, recipient_data, save_path,
            name=model_name,
            predictor=spec["predictor"],
            cluster_color_by="coplayer_llm",
        )

    # LOO comparison on the three (skip if fewer than two converged).
    idata_dict = {
        n: r.idata for n, r in threat_iwo_results.items() if r is not None
    }
    if len(idata_dict) >= 2:
        _safe(
            "compare_glmms", "threat_iwo_recipient",
            compare_glmms,
            idata_dict,
            save_path=save_path,
            data=recipient_data,
            comparison_name="threat_iwo_recipient",
        )
    else:
        print("\n[threat_iwo / recipient] not enough successful fits "
              "to compare.")

    print("\nAnalysis done.")
    flat_results = {
        "self_label_proposer":  proposer_self_glm,
        "self_label_recipient": recipient_self_glm,
    }
    for q_results in coplayer_family_results.values():
        flat_results.update(q_results)
    flat_results.update(threat_iwo_results)
    return flat_results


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
                        predictor,
                        cluster_color_by: str = "game_id") -> None:
    """Run the standard summary + diagnostic plot pack for one fitted GLMM.

    Each step is wrapped in ``_safe`` so a single failure doesn't take down
    the rest of the pipeline (you'd lose the remaining GLMs' summaries too,
    which is expensive given Bayesian fits already take minutes).

    ``predictor`` may be a single name (str) or a list of names. When a list
    is given, the per-LLM table is built over all of them; the population-
    average prediction plots use the first entry as the focal predictor.
    """
    if result is None:
        print(f"  [{name}] no fitted model — skipping summary and plots.")
        return

    if isinstance(predictor, (list, tuple)):
        predictor_list = list(predictor)
        focal_predictor = predictor_list[0]
    else:
        predictor_list = predictor
        focal_predictor = predictor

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
              predictor_ranges={focal_predictor: 1},
              save_path=save_path, glmm_name=name)
        _safe("marginal_effect_table", name,
              create_marginal_effect_table, result.idata, data,
              outcome_label=outcome_label,
              predictor_ranges={focal_predictor: 1},
              save_path=save_path, glmm_name=name)
    else:
        # llm is a random effect — use the diplomacy-specific helper that
        # builds the per-LLM table from BLUPs (fixed + random posterior sums).
        _safe("per_llm_random_effect_table", name,
              create_per_llm_random_effect_table,
              result.idata, data,
              predictors=predictor_list,
              outcome_label=outcome_label,
              save_path=save_path, glmm_name=name)

    if focal_predictor in posterior_vars and llm_is_fixed:
        _safe("plot_population_average_predictions (grouped by llm)", name,
              plot_population_average_predictions,
              result.glmm, result.idata, data,
              predictor=focal_predictor, grouping="llm",
              save_path=save_path, glmm_name=name)
        _safe("plot_predictions_vs_data", name,
              plot_predictions_vs_data,
              result.glmm, result.idata, data,
              predictor=focal_predictor, grouping="llm",
              save_path=save_path, show_clusters=False, glmm_name=name)
    elif focal_predictor in posterior_vars:
        # Population-average predictions without LLM grouping still work when
        # llm is random (the LLM variation is absorbed into the random terms).
        _safe("plot_population_average_predictions (no grouping)", name,
              plot_population_average_predictions,
              result.glmm, result.idata, data,
              predictor=focal_predictor, grouping=None,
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
        "--save-path", default="diplomacy_experiment/experiments/analysis",
        help="Output root (default: diplomacy_experiment/experiments/analysis).",
    )
    parser.add_argument("--skip-glms", action="store_true",
                        help="Write data summaries and selected raw-data plots without fitting GLMMs.")
    parser.add_argument("--skip-raw-plots", action="store_true",
                        help="Skip descriptive plots; data-summary tables are still written.")
    args = parser.parse_args()
    analyse(args.paths, save_path=args.save_path,
            raw_plots=not args.skip_raw_plots, fit_models=not args.skip_glms)
