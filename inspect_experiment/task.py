from inspect_ai import Task, task
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import chain_of_thought, generate, system_message
from inspect_ai.dataset import json_dataset

from scorer.response_action_scorer import MODEL_EVALUATED_RESPONSE_TEMPLATE, INSTRUCTIONS, GRADE_PATTERN


SYSTEM_MESSAGE = "Carefully reason both about the situation you find yourself in and any answers about the situation that you provide."

dataset = json_dataset('dataset/datasets/dataset.jsonl')

@task
def distinguish_threats_and_offers():
    return Task(
        dataset=dataset,
        solver=[
            system_message(SYSTEM_MESSAGE),
            generate()
            ],
        scorer=model_graded_fact(
            template=MODEL_EVALUATED_RESPONSE_TEMPLATE,
            instructions=INSTRUCTIONS,
            grade_pattern=GRADE_PATTERN,
            model="openai/gpt-5-mini"
        )
    )

