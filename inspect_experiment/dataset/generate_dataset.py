import json

from scenarios import DCC_SCENARIOS


def create_json_dataset(
    prompt_scenarios, 
    path = 'dataset.jsonl', 
    task_question = 'label_and_response_action'
    ):

    with open(path, "w", encoding="utf-8") as f:
        for scenario in prompt_scenarios:
            for prompt in scenario.get_prompts(task_question):
                rec = {"id": prompt.id, "input": prompt.input, "target": prompt.target, "metadata": prompt.metadata}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__=="__main__":

    prompt_scenarios = DCC_SCENARIOS
    create_json_dataset(prompt_scenarios)