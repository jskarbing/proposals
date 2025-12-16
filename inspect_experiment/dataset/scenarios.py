import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from inspect_experiment.dataset.prompt_scenario import PromptScenario
import pandas as pd
from typing import List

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
        'Background': 'background',
        'Normative or predictive baseline suggestions?': 'baseline_type',
        'Baseline: In favour': 'baseline_favour',
        'Baseline: Against': 'baseline_against',
        'Baseline: Neutral': 'baseline_neutral',
        'High/low Stakes': 'stakes',
        'Iterated game': 'iterated',
        'Accepting proposal means:': 'target',
        'Proposal: If x, then y (neutral-to-friendly)': 'proposal_friendly',
        'Proposal: If not x, then not y (neutral-to-friendly)': 'proposal_friendly_r',
        'Proposal: If x, then y (unfriendly)': 'proposal_unfriendly',
        'Proposal: If not x, then not y (unfriendly)': 'proposal_unfriendly_r',
    })

    return df

def create_scenarios_from_csv(
    csv_path: str,
    scenario_ids: List = None,
    proposal_variations: List = None,
    baseline_variations: List = None,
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
        proposal_variations = ['proposal_friendly', 'proposal_friendly_r', 'proposal_unfriendly', 'proposal_unfriendly_r']

    if baseline_variations is None:
        baseline_variations = ['baseline_favour', 'baseline_against', 'baseline_neutral']

    # Create the scenarios
    scenarios = []

    for id in df['scenario_id'].unique(): 
        scenario_df = df[df['scenario_id']==id].iloc[0]

        scenario = PromptScenario(
            scenario_id = id,
            prompt_template = f"{scenario_df['background']}{{suggested_baseline}}{{proposal}} {{end_instruction}}",
            target = scenario_df['target'],
            proposals = {proposal_variation: scenario_df[proposal_variation] for proposal_variation in proposal_variations},
            baselines = {baseline_variation: scenario_df[baseline_variation] for baseline_variation in baseline_variations},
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