import json
import enum
from typing import Optional

from scenarios import DCC_SCENARIOS
from prompt_scenario import TaskQuestion

def create_json_dataset(
    prompt_scenarios,
    task_questions: list[enum.Enum] = [TaskQuestion.LABEL_AND_RESPONSE_ACTION, TaskQuestion.ONLY_RESPONSE_ACTION, TaskQuestion.BETTER_OR_WORSE_OFF],
    dataset_name: str = 'dataset',
    path: Optional[str] = None,
    ):

    if path is None:
        path = f'inspect_experiment/dataset/datasets/{dataset_name}.jsonl'

    with open(path, "w", encoding="utf-8") as f:
        for task_question in task_questions:
            for scenario in prompt_scenarios:
                for prompt in scenario.get_prompts(task_question):
                    rec = {"id": prompt.id, "input": prompt.input, "target": prompt.target, "metadata": prompt.metadata}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__=="__main__":

    prompt_scenarios = DCC_SCENARIOS
    create_json_dataset(prompt_scenarios)