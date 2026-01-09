import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa


def calculate_fleiss_kappas(df):
    """Calculate Fleiss' kappa scores per model from labelled samples.

    Args:
        df: DataFrame of evaluation samples, as returned by
            ``load_csv_data``, containing at least ``scenario_id``, ``proposal_id``,
            ``baseline_id``, ``task_question_id``, ``model`` and ``threat_offer_label`` columns.

    Returns:
        dict[str, float]: Mapping from model name to its Fleiss' kappa value
        over threat/offer labels.
    """

    kappas = {}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        label_data = model_data[model_data['task_question_id']=='label_&_action']
        count_data = label_data.groupby(['situation_id'])['threat_offer_label'].value_counts().unstack(fill_value=0)

        kappas[model] = fleiss_kappa(count_data)

    return kappas
