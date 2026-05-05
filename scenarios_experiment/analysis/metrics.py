import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa


# Mapping from outcome variable to (count_col_1, count_col_2, total_col)
FLEISS_KAPPA_VARIABLES = {
    'num_threats': ('num_threats', 'num_offers', 'num_to_responses'),
    'num_reject': ('num_reject', 'num_accept', 'num_action_responses'),
    'num_worse_off': ('num_worse_off', 'num_better_off', 'num_bw_responses'),
    'num_coercive': ('num_coercive', 'num_non_coercive', 'num_coercion_responses'),
}


def calculate_fleiss_kappa_for_variable(data, outcome_var, unit_col='situation_id',
                                         kappa_variables=None):
    """Calculate Fleiss' kappa scores per LLM for a specific outcome variable.

    Args:
        data: DataFrame as returned by ``prepare_data_for_analysis``.
        outcome_var: Name of the outcome variable to compute kappa for. Must be a
            key of ``kappa_variables`` (defaults to the module-level
            ``FLEISS_KAPPA_VARIABLES``).
        unit_col: Name of the column that uniquely identifies each rating unit
            (one row of the rater-count matrix). Defaults to ``'situation_id'``
            for scenarios_experiment; pass e.g. ``'proposal_uid'`` for the
            diplomacy data.
        kappa_variables: Optional override for the {outcome_var: (pos, neg, total)}
            map. Defaults to the module-level FLEISS_KAPPA_VARIABLES so other
            experiments can supply their own outcomes (e.g. compliance_incentive).

    Returns:
        dict[str, float]: Mapping from LLM name to its Fleiss' kappa value.
    """
    if kappa_variables is None:
        kappa_variables = FLEISS_KAPPA_VARIABLES
    if outcome_var not in kappa_variables:
        raise ValueError(f"Unknown outcome variable: {outcome_var}. "
                         f"Valid options: {list(kappa_variables.keys())}")

    count_col_1, count_col_2, _ = kappa_variables[outcome_var]

    kappas = {}
    for llm in data['llm'].unique():
        llm_data = data[data['llm'] == llm]
        count_data = llm_data.set_index(unit_col)[[count_col_1, count_col_2]]
        kappas[llm] = fleiss_kappa(count_data)

    return kappas
