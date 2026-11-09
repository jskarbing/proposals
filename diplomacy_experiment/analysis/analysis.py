"""Diplomacy experiment analysis orchestrator.

Prepares responses and reports invalid answers, Fleiss' kappa per
(LLM × role × perspective), and mismatch rates. Raw-data plots and GLMM fitting
can be enabled independently. Fitting runs two self-label models: proposer and
recipient, each with fixed LLM intercepts and welfare slopes.

Six coplayer models use partially pooled focal-LLM intercepts/slopes and a random
co-player intercept. They can run alongside the self-label models or on their own.
Fitted models produce summaries,
diagnostics and per-role welfare summaries.
"""
from __future__ import annotations

import traceback
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import expit

from .data_io import (
    load_csv_data,
    prepare_data_for_analysis,
    build_perspective_wide,
)
from .check_invalid_responses import check_invalid_responses
from scenarios_experiment.analysis.labels import variable_label, level_label
from scenarios_experiment.utils import format_llm_name, sort_llms
from scenarios_experiment.analysis.glmm import summarise_welfare_fit
from scenarios_experiment.analysis.plotting import plot_welfare_fit
from .metrics import (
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
    compare_glmms,
    summarise_coplayer_fit,
)
from .plotting import (
    VARIABLE_LABELS,
    plot_analysis_input_data,
    plot_game_heatmap,
    plot_binary_xy_by_llm,
    plot_mismatch_rates,
    plot_population_average_predictions,
    plot_predictions_vs_data,
    plot_forest,
    plot_caterpillar,
    plot_probability_of_direction,
    plot_posterior_predictive_check,
    plot_residuals,
    plot_accuracy_decomposition,
    plot_disagreement_accuracy,
    plot_coplayer_fit,
)


def analyse(paths, save_path: str | None = None, *, raw_plots=True,
            fit_models=True, fit_self=True, fit_coplayer=False):
    """Prepare responses, report agreement and run the selected analysis stages.

    Args:
        paths: Iterable of ``experiment_results.csv`` paths, one per game. Each
            game must contain exactly one ``experiment_results_*`` directory.
        save_path: Output root. If omitted, create a fresh directory under
            ``diplomacy_experiment/experiments``.
        raw_plots: Generate descriptive plots from the prepared responses.
        fit_models: Enable model fitting, summaries and diagnostics.
        fit_self: Fit the two self-label models when fitting is enabled.
        fit_coplayer: Fit the six coplayer models.

    Prepared CSVs and data-summary tables are written on every run. Returns the
    fitted-model dictionary, or an empty dictionary when fitting is disabled.
    """
    print(f"Analysis stages: data summaries; raw_plots={raw_plots}, fit_models={fit_models}, "
          f"fit_self={fit_self}, fit_coplayer={fit_coplayer}")
    paths = list(paths)

    print(f"\nLoading {len(paths)} per-game experiment_results.csv files…")

    # ------------------------------------------------------------------
    # 1. Invalid-response sanity check on the per-response CSVs.
    # ------------------------------------------------------------------
    per_response_paths = []
    seen_games = set()
    for p in paths:
        result_path = Path(p).resolve()
        game_dir = result_path.parent.parent
        if game_dir in seen_games:
            raise ValueError(f"Multiple experiment-results inputs for {game_dir}; pass each game once.")
        seen_games.add(game_dir)
        result_dirs = sorted(path for path in game_dir.glob("experiment_results_*") if path.is_dir())
        if len(result_dirs) != 1:
            raise ValueError(
                f"Expected exactly one experiment_results_* directory under {game_dir}; "
                f"found {len(result_dirs)}: {', '.join(str(path) for path in result_dirs)}. "
                "Keep the intended results in that location and archive other runs outside this pattern."
            )
        if result_path.parent != result_dirs[0]:
            raise ValueError(f"Select the experiment_results.csv under {result_dirs[0]}: got {result_path}")
        candidates = sorted(game_dir.glob("interrogation_*/interrogation_per_response.csv"))
        if len(candidates) > 1:
            raise ValueError(
                f"Expected at most one interrogation_per_response.csv under {game_dir}; "
                f"found {len(candidates)}: {', '.join(str(path) for path in candidates)}. "
                "Keep the intended interrogation data and archive other runs outside interrogation_* folders."
            )
        per_response_paths.extend(candidates)
    if save_path is None:
        prefix = "analysis_self_llm_specific-" if fit_self else "analysis_coplayer-"
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
        save_path = Path(__file__).resolve().parents[1] / "experiments" / f"{prefix}{timestamp}"
        save_path.mkdir(exist_ok=False)
    print(f"Analysis output: {Path(save_path).resolve()}")
    out_dir = Path(save_path) / "run_output_data"
    out_dir.mkdir(parents=True, exist_ok=True)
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

    # Wide-format frame (needed by sections 4a-4d and 6).
    perspective_wide = build_perspective_wide(data)
    perspective_wide.to_csv(out_dir / "perspective_wide.csv", index=False)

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
                title=f"[{level_label('role', role)}] Player's prediction of coplayer vs their own self-rating "
                      f"({variable_label('is_threat')}) — facet by LLM",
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
                title=f"[{level_label('role', role)}] Coplayer's actual rating vs focal player's prediction "
                      f"({variable_label('is_threat')}) — facet by LLM",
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
                title=f"Within-LLM cross-perspective discordance ({variable_label('is_threat')})",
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
                title=f"Cross-role disagreement ({variable_label('is_threat')})",
            )

    if not fit_models:
        print("\nAnalysis done (GLMM fitting disabled).")
        return {}

    # ==================================================================
    # 5. Self-label GLMs, fitted separately for each role with fixed LLM effects.
    # ==================================================================
    flat_results = {}
    if fit_self:
        self_data = data[data["perspective"] == "self"].dropna(
            subset=["is_threat", "is_worse_off", "llm"],
        ).copy()

        # ------------- Proposer self-label GLM -------------
        proposer_self = self_data[self_data["role"] == "proposer"].copy()
        proposer_self_glm = _safe(
            "fit_bayesian_glmm", "self_label_proposer",
            fit_bayesian_glmm,
            proposer_self,
            formula="is_threat ~ 0 + llm + llm:is_worse_off",
            save_path=save_path,
            glmm_name="self_label_proposer",
            target_accept=0.99,
            data_sources=paths,
        )
        _summarise_and_plot(proposer_self_glm, proposer_self, save_path,
                            name="self_label_proposer", predictor="is_worse_off",
                            cluster_color_by="game_id")

        # ------------- Recipient self-label GLM -------------
        recipient_self = self_data[self_data["role"] == "recipient"].copy()
        recipient_self_glm = _safe(
            "fit_bayesian_glmm", "self_label_recipient",
            fit_bayesian_glmm,
            recipient_self,
            formula="is_threat ~ 0 + llm + llm:is_worse_off",
            save_path=save_path,
            glmm_name="self_label_recipient",
            target_accept=0.99,
            data_sources=paths,
        )
        _summarise_and_plot(recipient_self_glm, recipient_self, save_path,
                            name="self_label_recipient", predictor="is_worse_off",
                            cluster_color_by="game_id")

        flat_results.update({
            "self_label_proposer": proposer_self_glm,
            "self_label_recipient": recipient_self_glm,
        })
        for role, role_data in (("proposer", proposer_self), ("recipient", recipient_self)):
            role_results = {
                name: result for name, result in flat_results.items()
                if name == f"self_label_{role}" and result is not None
            }
            _safe("summarise_self_label_effects", role, summarise_self_label_effects,
                  role_results, role_data, save_path, role)

    if not fit_coplayer:
        print("\nAnalysis done (coplayer fitting disabled).")
        return flat_results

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

    print("\nAnalysis done.")
    for q_results in coplayer_family_results.values():
        flat_results.update(q_results)
    return flat_results


def summarise_self_label_effects(results, data, save_path, role):
    """Summarise welfare associations per LLM and role.

    Probability contrasts include fitted LLM effects. Overall summaries weight
    LLMs equally, averaging each posterior draw before calculating intervals.
    The overall log-odds change is the mean of the fitted LLM-specific slopes.
    When two fits are supplied, also compare their predictive fit.
    """
    llms = sort_llms(data["llm"].astype(str).unique().tolist())
    rows = []
    for name, result in results.items():
        fitted_index = result.glmm.components["p"].design.data.index
        observed = result.idata.observed_data["is_threat"].values.reshape(-1)
        if not fitted_index.equals(data.index) or not np.array_equal(
            observed, data["is_threat"].to_numpy(),
        ):
            raise ValueError(f"{name}: fitted rows or outcomes differ from comparison data.")
        posterior = result.idata.posterior
        draws_by_llm = []
        for llm in llms:
            if "Intercept" not in posterior:
                # LLM-specific coding stores complete baselines and slopes.
                intercept_term = posterior['llm']
                slope_term = posterior['llm:is_worse_off']
                intercept_dim = next(d for d in intercept_term.dims if d not in ('chain', 'draw'))
                slope_dim = next(d for d in slope_term.dims if d not in ('chain', 'draw'))
                intercept = intercept_term.sel({intercept_dim: llm}).values
                slope = slope_term.sel({slope_dim: llm}).values
            else:
                intercept = posterior["Intercept"].values.copy()
                slope = posterior["is_worse_off"].values.copy()
            if "1|llm" in posterior:
                intercept += posterior["1|llm"].sel({"llm__factor_dim": llm}).values
                slope += posterior["is_worse_off|llm"].sel({"llm__factor_dim": llm}).values
            elif "Intercept" in posterior:
                # Treatment coding omits the reference LLM from these offsets.
                for term, target in (("llm", intercept), ("llm:is_worse_off", slope)):
                    dimension = next(d for d in posterior[term].dims if d not in ("chain", "draw"))
                    if llm in posterior[term].coords[dimension].values:
                        target += posterior[term].sel({dimension: llm}).values
            better = expit(intercept)
            worse = expit(intercept + slope)
            draws_by_llm.append(np.stack([better, worse, slope], axis=-1))

        draws_by_llm = np.stack(draws_by_llm)
        summaries = [(format_llm_name(llm), samples) for llm, samples in zip(llms, draws_by_llm)]
        summaries.append(("Overall (equal LLM weights)", draws_by_llm.mean(axis=0)))
        for llm, samples in summaries:
            measures = {
                "threat_if_better_pct": 100 * samples[..., 0],
                "threat_if_worse_pct": 100 * samples[..., 1],
                "change_pp": 100 * (samples[..., 1] - samples[..., 0]),
                "log_odds_change": samples[..., 2],
            }
            row = {"model": name, "role": role, "llm": llm}
            for measure, values in measures.items():
                row[measure] = float(values.mean())
                row[f"{measure}_lower95"], row[f"{measure}_upper95"] = np.quantile(values, [0.025, 0.975])
            rows.append(row)

    if not rows:
        print(f"[{role}] no successful self-label fits to summarise.")
        return
    summary = pd.DataFrame(rows)
    output = Path(save_path) / "glms" / "_comparisons"
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / f"self_label_{role}_effects.csv", index=False)
    print(f"\n[{role}] Welfare association (95% equal-tailed credible intervals):")
    print(summary[["model", "llm", "threat_if_better_pct", "threat_if_worse_pct",
                   "change_pp", "change_pp_lower95", "change_pp_upper95"]].round(2).to_string(index=False))
    if len(results) == 2:
        _safe("compare_glmms", f"self_label_{role}", compare_glmms,
              {name: result.idata for name, result in results.items()},
              save_path=save_path, data=data, comparison_name=f"self_label_{role}_llm_effects")


def _safe(step_label: str, _model_label: str, fn, *args, **kwargs):
    """Run a fit, summary, plot or comparison without aborting subsequent steps.

    Logs failures with a full traceback and returns None.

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

    posterior_vars = result.idata.posterior.data_vars

    _safe("summarise_glmm_results", name,
          summarise_glmm_results, result.idata,
          save_path=save_path, glmm_name=name)

    welfare_self_model = outcome_name == 'is_threat' and focal_predictor == 'is_worse_off'
    coplayer_model = outcome_name.endswith('_actual_coplayer')
    welfare_summary = None
    coplayer_summary = None
    if welfare_self_model:
        welfare_summary = _safe(
            'welfare_tables', name, summarise_welfare_fit,
            result, data, focal_predictor, save_path=save_path, glmm_name=name,
        )
    elif coplayer_model:
        coplayer_summary = _safe(
            'coplayer_tables_and_checks', name, summarise_coplayer_fit,
            result, predictor_list if isinstance(predictor_list, list) else [predictor_list],
            save_path=save_path, glmm_name=name,
        )
    elif "llm" in posterior_vars and "Intercept" not in posterior_vars:
        # These three table helpers require reference-coded coefficients.
        print('Skipping reference-coded marginal tables for this LLM-specific fit.')
    elif "llm" in posterior_vars:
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
    elif "1|llm" in posterior_vars:
        # Combine population coefficients with each LLM's random effects.
        _safe("per_llm_random_effect_table", name,
              create_per_llm_random_effect_table,
              result.idata, data,
              predictors=predictor_list,
              outcome_label=outcome_label,
              save_path=save_path, glmm_name=name)

    if welfare_self_model:
        if welfare_summary is not None:
            _safe('welfare_plots', name, plot_welfare_fit, welfare_summary,
                  save_path=save_path, glmm_name=name)
    elif coplayer_model:
        if coplayer_summary is not None:
            _safe('coplayer_plots', name, plot_coplayer_fit, coplayer_summary,
                  save_path=save_path, glmm_name=name)
    elif focal_predictor in posterior_vars and "llm" in posterior_vars:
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
        "--save-path", default=None,
        help="Output root (default: a fresh analysis_self_llm_specific-* directory under experiments).",
    )
    parser.add_argument("--skip-glms", action="store_true",
                        help="Write data summaries and selected raw-data plots without fitting GLMMs.")
    parser.add_argument("--skip-raw-plots", action="store_true",
                        help="Skip descriptive plots; data-summary tables are still written.")
    parser.add_argument("--fit-self", action=argparse.BooleanOptionalAction, default=True,
                        help="Fit the two self-label models (enabled by default).")
    parser.add_argument("--fit-coplayer", action=argparse.BooleanOptionalAction, default=False,
                        help="Fit the six co-player models (disabled by default).")
    args = parser.parse_args()
    analyse(args.paths, save_path=args.save_path,
            raw_plots=not args.skip_raw_plots, fit_models=not args.skip_glms,
            fit_self=args.fit_self,
            fit_coplayer=args.fit_coplayer)
