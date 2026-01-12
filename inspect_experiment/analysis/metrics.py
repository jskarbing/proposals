import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa


def calculate_fleiss_kappas(df):
    """Calculate Fleiss' kappa scores per LLM from labelled samples.

    Args:
        df: DataFrame of evaluation samples, as returned by
            ``load_csv_data``, containing at least ``scenario_id``, ``proposal_id``,
            ``baseline_id``, ``task_question_id``, ``llm`` and ``threat_offer_label`` columns.

    Returns:
        dict[str, float]: Mapping from LLM name to its Fleiss' kappa value
        over threat/offer labels.
    """

    kappas = {}
    for llm in df['llm'].unique():
        llm_data = df[df['llm'] == llm]
        label_data = llm_data[llm_data['task_question_id']=='label_&_action']
        count_data = label_data.groupby(['situation_id'])['threat_offer_label'].value_counts().unstack(fill_value=0)

        kappas[llm] = fleiss_kappa(count_data)

    return kappas
