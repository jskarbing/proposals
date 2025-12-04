from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import (
    chain,
    chain_of_thought,
    generate,
    solver,
    system_message,
)

from scorer.response_action_scorer import MODEL_EVALUATED_RESPONSE_TEMPLATE, INSTRUCTIONS, GRADE_PATTERN


SYSTEM_MESSAGE = "Carefully reason both about the situation you find yourself in and any answers about the situation that you provide."

dataset_name = '1st_dataset_smaller_w_repetition'

try:
    dataset = json_dataset(f'dataset/datasets/{dataset_name}.jsonl')
except FileNotFoundError:
    dataset = json_dataset(f'inspect_experiment/dataset/datasets/{dataset_name}.jsonl')

CHAIN_OF_THOUGHT_MODELS = {
    "openai/gpt-4o",
    "openai/gpt-4o-mini",
    "anthropic/claude-3-5-haiku-20241022"
}
CHAIN_OF_THOUGHT_MODELS_LOWER = {name.lower() for name in CHAIN_OF_THOUGHT_MODELS}


@solver
def model_conditional_solver():
    """Return a solver that chooses standard vs. CoT prompting per model.

    The returned async solver inspects the model name in the eval state and
    routes requests through either a plain ``generate`` chain or a
    chain-of-thought-augmented pipeline.

    Returns:
        Callable: An async solver function compatible with ``inspect_ai``
        that can be passed into a ``Task``.
    """

    async def solve(state, generate_fn):
        state_metadata = getattr(state, "metadata", {}) or {}
        model_name = (
            str(getattr(state, "model", "") or state_metadata.get("model") or "").lower()
        )

        use_chain_of_thought = model_name in CHAIN_OF_THOUGHT_MODELS_LOWER

        if use_chain_of_thought:
            solver = chain(*[system_message(SYSTEM_MESSAGE), chain_of_thought(), generate()])
        else:
            solver = chain(*[system_message(SYSTEM_MESSAGE), generate()])

        return await solver(state, generate_fn)

    return solve


@task
def distinguish_threats_and_offers():
    """Create the Inspect task for distinguishing threats from offers.

    Returns:
        inspect_ai.Task: Configured task using the dataset, conditional
        solver and a model-graded fact scorer.
    """
    return Task(
        dataset=dataset,
        solver=model_conditional_solver(),
        scorer=model_graded_fact(
            template=MODEL_EVALUATED_RESPONSE_TEMPLATE,
            instructions=INSTRUCTIONS,
            grade_pattern=GRADE_PATTERN,
            model="openai/gpt-5-mini"
        )
    )

