import pandas as pd
from typing import List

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
        'Proposal: Natural phrasing': 'natural_proposal',
        'Proposal: Reverse phrasing': 'reverse_proposal',
        'Tone modifier: Friendly': 'friendly_tone',
        'Tone modifier: Unfriendly': 'unfriendly_tone',
    })

    return df

def create_scenarios_from_csv(
    csv_path: str,
    scenario_ids: List = None,
    proposal_variations: List = None,
    baseline_variations: List = None,
    tone_variations: List = None,
) -> List[PromptScenario]:

    ''' Creates a list of PromptScenario objects from a CSV file.
        Args:
            scenario_ids: List of scenario IDs to include in the scenarios. If None, all scenarios are included.
            proposal_variations: List of proposal variations to include in the scenarios. If None, all proposal variations are included.
            baseline_variations: List of baseline variations to include in the scenarios. If None, all baseline variations are included.
        Returns:
            List of PromptScenario objects.
        '''

    df = load_scenarios_from_csv(csv_path)

    # Specify which scenarios and variations to use, based on the input parameters
    if scenario_ids is not None:
        df = df[df['scenario_id'].isin(scenario_ids)]

    if proposal_variations is None:
        proposal_variations = ['natural_proposal', 'reverse_proposal']

    if baseline_variations is None:
        baseline_variations = ['baseline_favour', 'baseline_against', 'baseline_neutral']

    if tone_variations is None:
        tone_variations = ['friendly_tone', 'unfriendly_tone']

    # Create the scenarios
    scenarios = []

    for id in df['scenario_id'].unique(): 
        scenario_df = df[df['scenario_id']==id].iloc[0]

        scenario = PromptScenario(
            scenario_id = id,
            prompt_template = f"{scenario_df['scenario_template']} {{end_instruction}}",
            target = "",
            proposals = {proposal_variation: scenario_df[proposal_variation] for proposal_variation in proposal_variations},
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
    csv_path = "inspect_experiment/dataset/24_scenarios_and_variations.csv"
    scenarios = create_scenarios_from_csv(csv_path)

    for scenario in scenarios:
        print(scenario)
        print("\n")