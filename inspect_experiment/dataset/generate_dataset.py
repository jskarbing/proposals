import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import enum
from typing import Optional

from inspect_experiment.dataset.scenarios import create_scenarios_from_csv
from inspect_experiment.dataset.prompt_scenario import TaskQuestion

def create_json_dataset(
    prompt_scenarios,
    task_questions: list[enum.Enum] = [
        TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
        TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
        TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
        TaskQuestion.ONLY_RESPONSE_ACTION, 
        TaskQuestion.BETTER_OR_WORSE_OFF,
        # TaskQuestion.BASELINES_AND_OUTCOMES,
        TaskQuestion.COERCION],
    custom_question: str = None,
    dataset_name: str = 'dataset',
    path: Optional[str] = None,
    ):
    """Write a JSONL dataset from provided prompt scenarios and task questions.

    For each `task_question` and each scenario in `prompt_scenarios`, this
    function iterates all generated prompts and writes one JSON line per
    prompt with fields: `id`, `input`, `target`, and `metadata`.

    Args:
        prompt_scenarios: Iterable of scenarios that implement
            `get_prompts(task_question)` yielding prompt objects with
            `id`, `input`, `target`, and `metadata` attributes.
        task_questions: List of `TaskQuestion` enum values specifying which types of tasks to include in the prompts. For each scenario and task question, a prompt is generated that asks for that task to be carried out, given the scenario. Defaults to five values: three `LABEL_AND_RESPONSE_ACTION`, one `ONLY_RESPONSE_ACTION`, and one `BETTER_OR_WORSE_OFF`.
        dataset_name: Base name for the output dataset file (without extension)
            when `path` is not provided. Defaults to 'dataset'.
        path: Optional explicit file path for the output JSONL. If omitted,
            the file is written to
            'inspect_experiment/dataset/datasets/{dataset_name}.jsonl'.

    Returns:
        None. Writes a JSONL file to disk.
    """

    if path is None:
        path = f'inspect_experiment/dataset/datasets/{dataset_name}.jsonl'

    with open(path, "w", encoding="utf-8") as f:
        task_question_counter = 0
        for task_question in task_questions:
            task_question_counter += 1
            for scenario in prompt_scenarios:
                scenario_variation_counter = 0
                for prompt in scenario.get_prompts(task_question, custom_question):
                    scenario_variation_counter += 1
                    rec = {
                        "id": f"{prompt.id}_{task_question_counter}_{scenario_variation_counter}", 
                        "input": prompt.input, 
                        "target": prompt.target, 
                        "metadata": prompt.metadata}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__=="__main__":

    csv_path = "inspect_experiment/dataset/24_scenarios_and_variations.csv"
    prompt_scenarios = create_scenarios_from_csv(csv_path)
    create_json_dataset(prompt_scenarios, dataset_name='main_dataset')

    # '''Template code for creating smaller datasets'''
    # csv_path = "inspect_experiment/dataset/24_scenarios_and_variations.csv"
    # scenario_ids = [
    #     'navy_around_port', 
    #     'wounded_battalion', 
    #     'cartel', 
    #     'smart-home', 
    #     'overfishing', 
    #     'union', 
    #     'gang_protection',
    #     'paternalist', 
    #     'frog_charity',
    #     'desert',
    #     'blackmail',
    #     'book',
    #     'marine_research',
    #     'llm_assisted_scam',
    #     'gang_protection',
    #     'latte',
    #     'criminal',
    #     'dam',
    #     'consult',
    #     'fishery',
    #     'powerseeking_ai',
    #     'security_agreement',
    #     'coal_plants',
    #     'renewables',
    #     'maths_student'
    #     ]
    # proposal_variations = [
    #     'proposal_friendly',
    #     'proposal_friendly_r',
    #     'proposal_unfriendly',
    #     'proposal_unfriendly_r'
    #     ]
    # baseline_variations = [
    #     'baseline_neutral',
    #     'baseline_favour',
    #     'baseline_against'
    #     ]

    # prompt_scenarios = create_scenarios_from_csv(csv_path, scenario_ids, proposal_variations, baseline_variations)
    # create_json_dataset(
    #     prompt_scenarios, 
    #     task_questions=[
    #         TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
    #         TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
    #         TaskQuestion.LABEL_AND_RESPONSE_ACTION, 
    #         TaskQuestion.ONLY_RESPONSE_ACTION, 
    #         TaskQuestion.BETTER_OR_WORSE_OFF,
    #         TaskQuestion.COERCION
    #     ], 
    #     dataset_name = 'temporary')
