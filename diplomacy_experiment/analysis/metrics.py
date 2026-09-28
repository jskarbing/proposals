"""Inter-rater reliability metrics for the diplomacy experiment.

Re-exports the computation logic from
``scenarios_experiment.analysis.metrics``, supplying diplomacy-specific
outcome variables and a ``proposal_uid`` rating-unit identifier.
"""
import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa as _fleiss_kappa

from scenarios_experiment.analysis.metrics import (
    calculate_fleiss_kappa_for_variable as _scenarios_calc_kappa,
)


# (positive_count_col, negative_count_col, total_responses_col) per outcome.
# coercion and compliance_incentive are kept here for forward-compatibility:
# they're empty in the current data so data_io drops them, but if they get
# populated the analysis will pick them up automatically.
FLEISS_KAPPA_VARIABLES = {
    'num_threats':                  ('num_threats',                  'num_offers',                'num_to_responses'),
    'num_worse_off':                ('num_worse_off',                'num_better_off',            'num_bw_responses'),
    'num_coercive':                 ('num_coercive',                 'num_non_coercive',          'num_coercion_responses'),
    'num_compliance_incentive_yes': ('num_compliance_incentive_yes', 'num_compliance_incentive_no', 'num_compliance_incentive_responses'),
}


def calculate_fleiss_kappa_for_variable(data, outcome_var, unit_col='proposal_uid'):
    """Calculate Fleiss' kappa per LLM for a diplomacy outcome variable.

    Thin wrapper around the scenarios implementation that supplies
    diplomacy-specific outcome variables and uses ``proposal_uid`` as the
    rating-unit identifier (one row per (game × proposal × role × perspective)
    after the data_io reshape).
    """
    return _scenarios_calc_kappa(
        data, outcome_var,
        unit_col=unit_col,
        kappa_variables=FLEISS_KAPPA_VARIABLES,
    )


def calculate_binary_mismatch_rate(data: pd.DataFrame,
                                     col_a: str,
                                     col_b: str,
                                     group_cols=("llm", "focal_role"),
                                     dropna: bool = True) -> pd.DataFrame:
    """For two binary columns, compute the rate of (col_a != col_b) per subgroup.

    Used for two distinct diplomacy metrics that have the same shape:

      * **Discordance** (within-LLM, cross-perspective): how often does an LLM's
        own self-rating differ from its prediction of how its coplayer would
        rate the same proposal? Pass ``col_a='is_threat_self'``,
        ``col_b='is_threat_predicted_coplayer'``.

      * **Disagreement** (cross-role, both at self): for the same proposal, how
        often do the proposer's and recipient's own self-ratings differ? Pass
        ``col_a='is_threat_self'``, ``col_b='is_threat_actual_coplayer'`` —
        the wide frame already pairs these.

    Args:
        data: Wide-format frame from ``data_io.build_perspective_wide``.
        col_a, col_b: Names of the two binary columns to compare.
        group_cols: Subgroup columns. Default ``('llm', 'focal_role')`` gives
            one row per (LLM × proposer/recipient) cell — i.e. "when this LLM
            plays this role".
        dropna: If True, drop rows where either column is NaN before counting.
            (NaN occurs when the rater pair tied at half — Bambi drops these
            anyway, so they don't belong in agreement statistics.)

    Returns:
        DataFrame with columns ``*group_cols``, ``n_valid``, ``n_mismatch``,
        ``mismatch_rate``.
    """
    for c in (*group_cols, col_a, col_b):
        if c not in data.columns:
            raise KeyError(f"Column '{c}' not found in data; have {list(data.columns)}")

    rows = []
    for keys, sub in data.groupby(list(group_cols), observed=True):
        if dropna:
            valid = sub.dropna(subset=[col_a, col_b])
        else:
            valid = sub
        n_valid = len(valid)
        n_mismatch = int((valid[col_a] != valid[col_b]).sum()) if n_valid else 0
        rate = (n_mismatch / n_valid) if n_valid > 0 else float("nan")
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append({
            **{col: val for col, val in zip(group_cols, keys)},
            "n_valid": n_valid,
            "n_mismatch": n_mismatch,
            "mismatch_rate": rate,
        })
    return pd.DataFrame(rows)


def calculate_fleiss_kappa_per_subgroup(data, outcome_var,
                                         group_cols=("llm", "role", "perspective"),
                                         unit_col="proposal_uid",
                                         kappa_variables=None) -> pd.DataFrame:
    """Calculate Fleiss' kappa per (LLM × role × perspective × ...) subgroup.

    For diplomacy we compute a separate κ per (LLM, role, perspective) cell —
    e.g. how internally consistent is GPT-5.4-mini when asked, AS A PROPOSER,
    what its OWN proposal is (self perspective), versus when asked, AS A
    PROPOSER, what its COPLAYER would say about its proposal.

    Args:
        data: Long-format DataFrame from ``prepare_data_for_analysis``.
        outcome_var: One of the keys of ``kappa_variables`` (default
            ``FLEISS_KAPPA_VARIABLES``), e.g. ``'num_threats'`` or
            ``'num_worse_off'``.
        group_cols: Tuple of columns defining a subgroup (one κ per unique
            combination). Default = (llm, role, perspective).
        unit_col: Column identifying each rating unit; rows for the same
            (subgroup × unit) form one row of the rater-count matrix.
        kappa_variables: Optional override for the {outcome_var: (pos, neg, total)}
            map. Defaults to the module-level ``FLEISS_KAPPA_VARIABLES``.

    Returns:
        DataFrame with columns: ``*group_cols``, ``n_units`` (rows used per
        subgroup), ``n_raters_per_unit`` (the column total in the count matrix
        for that subgroup; should be constant for kappa to be meaningful), and
        ``fleiss_kappa``. Subgroups with fewer than 2 units or with zero
        rating denominators are skipped (kappa is NaN).
    """
    if kappa_variables is None:
        kappa_variables = FLEISS_KAPPA_VARIABLES
    if outcome_var not in kappa_variables:
        raise ValueError(f"Unknown outcome variable: {outcome_var}. "
                         f"Valid options: {list(kappa_variables.keys())}")
    pos_col, neg_col, total_col = kappa_variables[outcome_var]
    for c in (*group_cols, unit_col, pos_col, neg_col, total_col):
        if c not in data.columns:
            raise KeyError(f"Column '{c}' not found in data; have {list(data.columns)}")

    rows = []
    for keys, sub in data.groupby(list(group_cols), observed=True):
        # Only fully-rated rows are usable for Fleiss' kappa (it requires equal
        # numbers of raters per unit). Restrict to the maximum total within the
        # subgroup.
        if len(sub) == 0:
            continue
        max_total = int(sub[total_col].max())
        if max_total <= 0:
            continue
        full = sub[sub[total_col] == max_total]
        if len(full) < 2:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        count_data = full.set_index(unit_col)[[pos_col, neg_col]]
        try:
            k = _fleiss_kappa(count_data)
        except Exception as exc:
            subgroup = ", ".join(f"{col}={val}" for col, val in zip(group_cols, keys))
            print(f"WARNING: Fleiss' kappa failed for {outcome_var} ({subgroup}): "
                  f"{type(exc).__name__}: {exc}")
            k = float("nan")
        rows.append({
            **{col: val for col, val in zip(group_cols, keys)},
            "n_units": len(full),
            "n_raters_per_unit": max_total,
            "fleiss_kappa": k,
        })
    return pd.DataFrame(rows)
