"""GLMM helpers for the diplomacy experiment.

The fitting / summarising / table / comparison logic lives in
``scenarios_experiment.analysis.glmm``; we re-export from it rather than
duplicating. ``create_per_llm_random_effect_table`` (random-LLM analogue of
the fixed-effect per-LLM tables) was first written here, then moved to
scenarios when scenarios switched to random-effect LLM too.
"""
from scenarios_experiment.analysis.glmm import (  # noqa: F401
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
