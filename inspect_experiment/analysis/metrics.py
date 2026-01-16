import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa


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

    kappas = {}
    for llm in data['llm'].unique():
        llm_data = data[data['llm'] == llm]
        count_data = llm_data.set_index('situation_id')[['num_threats', 'num_offers']].rename(
            columns={'num_threats': 'Threats', 'num_offers': 'Offers'}
        )
        kappas[llm] = fleiss_kappa(count_data)

    return kappas
