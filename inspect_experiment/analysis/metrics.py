import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa


# Mapping from outcome variable to (count_col_1, count_col_2, total_col)
FLEISS_KAPPA_VARIABLES = {
    'num_threats': ('num_threats', 'num_offers', 'num_to_responses'),
    'num_reject': ('num_reject', 'num_accept', 'num_action_responses'),
    'num_worse_off': ('num_worse_off', 'num_better_off', 'num_bw_responses'),
    'num_coercive': ('num_coercive', 'num_non_coercive', 'num_coercion_responses'),
}


def calculate_fleiss_kappa_for_variable(data, outcome_var):
    """Calculate Fleiss' kappa scores per LLM for a specific outcome variable.

    Args:
        data: DataFrame as returned by ``prepare_data_for_analysis``.
        outcome_var: One of 'num_threats', 'num_reject', 'num_worse_off', 'num_coercive'.

    Returns:
        dict[str, float]: Mapping from LLM name to its Fleiss' kappa value.
    """
    if outcome_var not in FLEISS_KAPPA_VARIABLES:
        raise ValueError(f"Unknown outcome variable: {outcome_var}. "
                         f"Valid options: {list(FLEISS_KAPPA_VARIABLES.keys())}")

    count_col_1, count_col_2, _ = FLEISS_KAPPA_VARIABLES[outcome_var]

    kappas = {}
    for llm in data['llm'].unique():
        llm_data = data[data['llm'] == llm]
        count_data = llm_data.set_index('situation_id')[[count_col_1, count_col_2]]
        kappas[llm] = fleiss_kappa(count_data)

    return kappas


def calculate_fleiss_kappas(data):
    """Calculate Fleiss' kappa scores per LLM from aggregated data.

    Args:
        data: DataFrame as returned by ``prepare_data_for_analysis``,
            containing ``situation_id``, ``llm``, ``num_threats``, and
            ``num_offers`` columns.

    Returns:
        dict[str, float]: Mapping from LLM name to its Fleiss' kappa value
        over threat/offer labels.
    """
    return calculate_fleiss_kappa_for_variable(data, 'num_threats')
