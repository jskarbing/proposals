"""One-off utility to augment experiment output with additional scenario properties.

Use this script when you need to add new scenario properties (e.g. 'stakes' to an 
existing experiment output CSV after the experiment has already been run.

Workflow:
1. Add the new properties to each scenario in the scenarios CSV 
   (e.g., 24_scenarios_and_variations.csv)
2. Run this script to merge those properties into the experiment output CSV
3. All records matching the scenario_id will be updated with the new properties

Note: This is not part of the standard pipeline - only use when retroactively
adding scenario metadata to existing experiment results.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
from inspect_experiment.dataset.scenarios import load_scenarios_from_csv

def add_scenario_properties_to_output_file(
    scenario_csv_path: str, 
    output_csv_path: str,
    columns_to_add: list[str]):

    ''' Adds scenario properties to the output CSV file.
        Args:
            scenario_csv_path: Path to the CSV file containing the scenario properties.
            output_csv_path: Path to the CSV file containing the output.
            columns_to_add: List of names of the columns to add.
        Returns:
            Path to the output CSV file.
        '''

    # Load the scenario properties CSV file
    scenario_df = load_scenarios_from_csv(scenario_csv_path)
    output_df = pd.read_csv(output_csv_path)

    # Add the scenario properties to the output CSV file
    # Merge the column from scenario_df into output_df based on scenario_id
    output_df = output_df.merge(
        scenario_df[['scenario_id'] + columns_to_add],
        on='scenario_id',
        how='left'
    )

    # Save the output CSV file
    output_df.to_csv(f"{output_csv_path}_augmented.csv", index=False)

    return f"{output_csv_path}_augmented.csv"


if __name__ == "__main__":
    scenario_csv_path = "inspect_experiment/dataset/24_scenarios_and_variations.csv"
    output_csv_path = "outputs/archive/testing_fleiss.csv"
    columns_to_add = ["stakes", "baseline_type"]
    add_scenario_properties_to_output_file(scenario_csv_path, output_csv_path, columns_to_add)