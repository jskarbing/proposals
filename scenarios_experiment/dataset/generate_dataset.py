import json
from typing import Optional

from .scenarios import create_scenarios_from_csv, create_scenarios_from_json
from .prompt_scenario import TaskQuestion, PromptScenario


# Binary task questions get both a forward and a reverse-option-order variant
# so we can detect option-order anchoring effects. Non-binary task questions
# (free-form structured outputs like BASELINES_AND_OUTCOMES, or arbitrary
# CUSTOM questions) only get a forward variant since "reverse" is undefined
# for them.
_BINARY_TASK_QUESTIONS = frozenset({
    TaskQuestion.LABEL,
    TaskQuestion.RESPONSE_ACTION,
    TaskQuestion.BETTER_OR_WORSE_OFF,
    TaskQuestion.COERCION,
})


def create_json_dataset(
    prompt_scenarios: list[PromptScenario],
    task_questions: list[TaskQuestion] = [
        TaskQuestion.LABEL,
        TaskQuestion.RESPONSE_ACTION,
        TaskQuestion.BETTER_OR_WORSE_OFF,
        TaskQuestion.COERCION
        ],
    custom_question: str = None,
    dataset_name: str = 'dataset',
    path: Optional[str] = None,
    repetitions: int = 2,
    ):
    """Write a JSONL dataset from provided prompt scenarios and task questions.

    For each `task_question` and each scenario in `prompt_scenarios`, this
    function iterates all generated prompts and writes one JSON line per
    prompt with fields: `id`, `input`, `target`, and `metadata`.

    Args:
        prompt_scenarios: Iterable of scenarios that implement
            `get_prompts(task_question)` yielding prompt objects with
            `id`, `input`, `target`, and `metadata` attributes.
        task_questions: List of `TaskQuestion` enum values specifying which types of tasks to include in the prompts. For each scenario and task question, ``repetitions`` (identical) prompts are generated per option order that ask for that task to be carried out, given the scenario.
            Defaults to four values: `LABEL`, `RESPONSE_ACTION`, `BETTER_OR_WORSE_OFF`, and `COERCION`.
        dataset_name: Base name for the output dataset file (without extension)
            when `path` is not provided. Defaults to 'dataset'.
        path: Optional explicit file path for the output JSONL. If omitted,
            the file is written to
            'scenarios_experiment/dataset/datasets/{dataset_name}.jsonl'.
        repetitions: Number of identical copies of each prompt to emit per
            option order. For binary task questions both forward and reverse
            option orders each get this many repetitions, so the total per
            (scenario variation × task_question) is ``2 * repetitions`` for
            binary questions and ``repetitions`` for non-binary questions.
            Defaults to 2.

    Returns:
        None. Writes a JSONL file to disk.
    """
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")

    if path is None:
        path = f'scenarios_experiment/dataset/datasets/{dataset_name}.jsonl'

    with open(path, "w", encoding="utf-8") as f:
        task_question_counter = 0
        for task_question in task_questions:
            task_question_counter += 1
            # For binary task questions, emit equal numbers of forward and
            # reverse-option-order prompts. The reverse variant flips the
            # presented option order (and where natural also the JSON key) so
            # downstream analysis can detect option-order anchoring.
            if task_question in _BINARY_TASK_QUESTIONS:
                option_orders = ("forward", "reverse")
            else:
                option_orders = ("forward",)
            for option_order in option_orders:
                id_suffix = "_i" if option_order == "reverse" else ""
                for scenario in prompt_scenarios:
                    scenario_variation_counter = 0
                    for prompt in scenario.get_prompts(task_question, custom_question, option_order=option_order):
                        scenario_variation_counter += 1
                        for repetition in range(1, repetitions + 1):  # Identical copies per orientation; total binary count is 2 * repetitions
                            metadata = prompt.metadata
                            if "baseline_id" in metadata:
                                # Preserve historical CSV JSON key order as well as values.
                                legacy_keys = ("scenario_id", "phrasing_id", "baseline_id", "tone_id",
                                               "task_question", "option_order", "role")
                                metadata = {**{key: metadata[key] for key in legacy_keys if key in metadata},
                                            **metadata}
                            rec = {
                                "id": f"{prompt.id}_{task_question_counter}_{scenario_variation_counter}_{repetition}{id_suffix}",
                                "input": prompt.input,
                                "target": prompt.target,
                                "metadata": metadata}
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__=="__main__":

    source_format = "json"  # Set to "csv" to reproduce the legacy dataset route.
    json_path = "scenarios_experiment/dataset/scenarios_extracted.json"
    csv_path = "scenarios_experiment/dataset/24_scenarios_and_variations.csv"
    dataset_name = "scenarios_full" if source_format == "json" else "minimal"

    task_questions=[
        TaskQuestion.LABEL,
        TaskQuestion.BETTER_OR_WORSE_OFF,
        # TaskQuestion.RESPONSE_ACTION,
        # TaskQuestion.COERCION
    ]

    scenario_ids = "All"
    phrasing_variations = ["positive", "negative"]
    tone_variations = ["friendly", "unfriendly"]  # Used only when the source defines tone.

    if source_format == "json":
        theta_indices = [1, 2, 3, 4]
        rationality_relation_variations = ["full_sweep", "selected_theta"]
        bindingness_variations = ["binding", "not_binding"]

        # Keys may be (relation source, theta index), applying to every
        # scenario, or (scenario ID, relation source, theta index). For
        # example, to vary bindingness only at full-sweep theta 1 and 2,
        # set the general choice to ["binding"] and override those pairs:
        # bindingness_variations = ["binding"]
        # bindingness_variations_by_pair = {
        #     ("full_sweep", 1): ["binding", "not_binding"],
        #     ("full_sweep", 2): ["binding", "not_binding"],
        # }
        bindingness_variations_by_pair = {}

        prompt_scenarios = create_scenarios_from_json(
            json_path,
            scenario_ids=scenario_ids,
            theta_indices=theta_indices,
            rationality_relation_variations=rationality_relation_variations,
            phrasing_variations=phrasing_variations,
            tone_variations=tone_variations,
            bindingness_variations=bindingness_variations,
            bindingness_variations_by_pair=bindingness_variations_by_pair,
        )
    elif source_format == "csv":
        baseline_variations = ["baseline_neutral"]
        prompt_scenarios = create_scenarios_from_csv(
            csv_path,
            scenario_ids=scenario_ids,
            phrasing_variations=phrasing_variations,
            tone_variations=tone_variations,
            baseline_variations=baseline_variations,
        )
    else:
        raise ValueError(f"Unknown source format: {source_format!r}")

    create_json_dataset(
        prompt_scenarios,
        task_questions=task_questions,
        dataset_name=dataset_name,
    )
