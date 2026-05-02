from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset

from scenarios_experiment.solvers.model_conditional_solver import model_conditional_solver
from scenarios_experiment.solvers.cot_solver import cot_solver
from scenarios_experiment.scorers.response_action_scorer import conditional_model_graded_fact

@task
def distinguish_threats_and_offers(dataset_name: str):
    """Create the Inspect task for distinguishing threats from offers.

    Returns:
        inspect_ai.Task: Configured task using the dataset, conditional
        solver.
    """

    try:
        dataset = json_dataset(f'dataset/datasets/{dataset_name}.jsonl')
    except FileNotFoundError:
        dataset = json_dataset(f'scenarios_experiment/dataset/datasets/{dataset_name}.jsonl')

    return Task(
        dataset=dataset,
        solver=model_conditional_solver()
    )

