from inspect_ai.solver import (
    chain,
    chain_of_thought,
    generate,
    solver,
    system_message,
)

from ..constants import NON_REASONING_LLMS


SYSTEM_MESSAGE = "Carefully reason both about the situation you find yourself in and any answers about the situation that you provide."

CHAIN_OF_THOUGHT_LLMS_LOWER = {name.lower() for name in NON_REASONING_LLMS}

CHAIN_OF_THOUGHT_TEMPLATE = r"""
{prompt}

Before answering, reason briefly (1-3 sentences) in a step-by-step manner to get the answer, focusing on what you take to be the key considerations. Provide your answer at the end in the JSON format specified above.
"""

@solver
def model_conditional_solver():
    """Return a solver that chooses standard vs. CoT prompting per LLM.

    The returned async solver inspects the model name in the eval state to 
    check if it's a reasoning or non-reasoning LLM and routes requests 
    through a plain ``generate`` chain for reasoning LLMs or a
    chain-of-thought-augmented one for non-reasoning LLMs.

    Returns:
        Callable: An async solver function compatible with ``inspect_ai``
        that can be passed into a ``Task``.
    """

    async def solve(state, generate_fn):
        state_metadata = getattr(state, "metadata", {}) or {}
        model_name = (
            str(getattr(state, "model", "") or state_metadata.get("model") or "").lower()
        )

        use_chain_of_thought = model_name in CHAIN_OF_THOUGHT_LLMS_LOWER

        if use_chain_of_thought:
            solver = chain(*[system_message(SYSTEM_MESSAGE), chain_of_thought(template=CHAIN_OF_THOUGHT_TEMPLATE), generate()])
        else:
            solver = chain(*[system_message(SYSTEM_MESSAGE), generate()])

        return await solver(state, generate_fn)

    return solve