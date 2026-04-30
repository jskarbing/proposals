import pandas as pd
from typing import List, Union

from .prompt_scenario import PromptScenario

def load_scenarios_from_csv(csv_path: str):
    ''' Loads the scenarios and variations from a CSV file.
        Args:
            csv_path: Path to the CSV file containing the scenarios and variations.
        Returns:
            DataFrame containing the scenarios and variations.
        '''

    df = pd.read_csv(csv_path)

    df = df.rename(columns={
        'Scenario ID': 'scenario_id',
        'Scenario template text': 'scenario_template',
        'Normative or predictive baseline suggestions?': 'baseline_type',
        'Baseline: In favour': 'baseline_favour',
        'Baseline: Against': 'baseline_against',
        'Baseline: Neutral': 'baseline_neutral',
        'High/low Stakes': 'stakes',
        'Iterated game': 'iterated',
        'Phrasing: Positive phrasing': 'positive',
        'Phrasing: Negative phrasing': 'negative',
        'Tone modifier: Friendly': 'friendly',
        'Tone modifier: Unfriendly': 'unfriendly',
    })

    return df

def create_scenarios_from_csv(
    csv_path: str,
    scenario_ids: Union[str, List[str]] = "All",
    phrasing_variations: List = ['positive', 'negative'],
    tone_variations: List = ['friendly', 'unfriendly'],
    baseline_variations: List = ['baseline_against', 'baseline_neutral', 'baseline_favour'],
) -> List[PromptScenario]:

    ''' Creates a list of PromptScenario objects from a CSV file.
        Args:
            csv_path: The path to the CSV file containing all scenarios and variations.
            scenario_ids: List of scenario IDs to include in the scenarios. If "All", all scenarios are included.
            phrasing_variations: List of phrasing variations to include in the scenarios.
            tone_variations: List of tone variations to include in the scenarios.
            baseline_variations: List of baseline variations to include in the scenarios.
        Returns:
            List of PromptScenario objects.
        '''

    df = load_scenarios_from_csv(csv_path)

    # Specify which scenarios and variations to use, based on the input parameters
    if scenario_ids != "All":
        df = df[df['scenario_id'].isin(scenario_ids)]

    # Create the scenarios
    scenarios = []

    for id in df['scenario_id'].unique(): 
        scenario_df = df[df['scenario_id']==id].iloc[0]

        scenario = PromptScenario(
            scenario_id = id,
            role = scenario_df['Role'],
            prompt_template = f"{scenario_df['scenario_template']} {{end_instruction}}",
            target = "",
            proposal_phrasings = {phrasing_variation: scenario_df[phrasing_variation] for phrasing_variation in phrasing_variations},
            baselines = {baseline_variation: scenario_df[baseline_variation] for baseline_variation in baseline_variations},
            tones = {tone_variation: scenario_df[tone_variation] for tone_variation in tone_variations},
            additional_metadata = {
                "baseline_type": scenario_df['baseline_type'],
                "stakes": scenario_df['stakes']
            }
        )

        scenarios.append(scenario)

    return scenarios


if __name__ == '__main__':
    csv_path = "scenarios_experiment/dataset/24_scenarios_and_variations.csv"
    scenarios = create_scenarios_from_csv(csv_path)

    for scenario in scenarios:
        print(scenario)
        print("\n")