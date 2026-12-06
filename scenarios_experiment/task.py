from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset

from scenarios_experiment.solvers.model_conditional_solver import model_conditional_solver
from scenarios_experiment.pipeline_utils.experiment_inputs import resolve_dataset_path

@task
def distinguish_threats_and_offers(dataset_name: str = None, *, dataset_path: str = None):
    """Create the Inspect task for distinguishing threats from offers.

    Supply either a dataset name or an explicit JSONL path. The runner uses
    the saved experiment input path.

    Returns:
        inspect_ai.Task: Configured task using the dataset, conditional
        solver.
    """

    dataset = json_dataset(str(resolve_dataset_path(dataset_name, dataset_path)))

    return Task(
        dataset=dataset,
        solver=model_conditional_solver()
    )

