import json
import hashlib
from pathlib import Path
from typing import Optional

from .scenarios import create_scenarios_from_csv, create_scenarios_from_json
from .prompt_scenario import TaskQuestion, PromptScenario
from .paths import SOURCE_ROOT, GENERATED_ROOT, generated_dataset_path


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
            'scenarios_experiment/dataset/generated/{dataset_name}/dataset.jsonl'.
        repetitions: Number of identical copies of each prompt to emit per
            option order. For binary task questions both forward and reverse
            option orders each get this many repetitions, so the total per
            (scenario variation × task_question) is ``2 * repetitions`` for
            binary questions and ``repetitions`` for non-binary questions.
            Defaults to 2.

    Returns:
        None. Writes a JSONL file to disk.
    """
    prompt_scenarios = list(prompt_scenarios)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}")
    if not task_questions or len(set(task_questions)) != len(task_questions):
        raise ValueError('Select at least one task question, without duplicates')
    for scenario in prompt_scenarios:
        for question in task_questions:
            if not isinstance(question, TaskQuestion):
                raise ValueError('task_questions must contain TaskQuestion values')
            if scenario.allowed_task_questions is not None and question.value not in scenario.allowed_task_questions:
                raise ValueError(f'{scenario.scenario_id}: task {question.value!r} is not allowed by the supplier')

    if path is None:
        path = generated_dataset_path(dataset_name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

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
                            # Dataset identity prevents collisions when published datasets are pooled.
                            prefix = f"{metadata['dataset_id']}::" if 'dataset_id' in metadata else ''
                            rec = {
                                "id": f"{prefix}{prompt.id}_{task_question_counter}_{scenario_variation_counter}_{repetition}{id_suffix}",
                                "input": prompt.input,
                                "target": prompt.target,
                                "metadata": metadata}
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def generate_from_export(source, *, path=None, task_questions=None, repetitions=2,
                         supplier_revision=None):
    """Generate a DTO task dataset and byte-preserving supplier provenance sidecars.

    Defaults are T/O plus welfare for DTO1/2, and T/O for DTO3/4. The
    supplementary source inventory is never read. ``supplier_revision`` records
    a known supplier commit/release, or remains null when none was supplied.
    """
    from .export_loader import load_dataset_export
    from .export_schema import DTO_DATASETS

    exported = load_dataset_export(source)
    dataset_id = exported.manifest['dataset_id']
    if task_questions is None:
        task_questions = [TaskQuestion(value) for value in DTO_DATASETS[dataset_id][3]]
    output = Path(path) if path is not None else generated_dataset_path(dataset_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    create_json_dataset(exported.scenarios, task_questions=task_questions,
                        path=str(output), repetitions=repetitions)
    supplier_path = output.with_suffix('.source_manifest.json')
    supplier_path.write_bytes(exported.manifest_bytes)
    generation = {
        'schema_version': 1,
        'dataset_id': dataset_id,
        'dataset_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'supplier_manifest': supplier_path.name,
        'supplier_manifest_sha256': hashlib.sha256(exported.manifest_bytes).hexdigest(),
        'supplier_revision': supplier_revision,
        'task_questions': [question.value for question in task_questions],
        'binary_option_orders': ['forward', 'reverse'],
        'repetitions': repetitions,
    }
    output.with_suffix('.generation.json').write_text(
        json.dumps(generation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return output


def main():
    """Generate published DTO datasets locally, without evaluating any models."""
    import argparse
    from .export_schema import DTO_DATASETS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DTO_DATASETS, default='dto1_scripted_full_binding')
    parser.add_argument('--all', action='store_true', help='Generate all four DTO datasets')
    parser.add_argument('--source-root', type=Path, default=SOURCE_ROOT)
    parser.add_argument('--output-dir', type=Path, default=GENERATED_ROOT,
                        help='Parent directory for generated dataset folders')
    parser.add_argument('--tasks', nargs='+', choices=[q.value for q in TaskQuestion if q != TaskQuestion.CUSTOM])
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--supplier-revision', help='Supplier commit or release, when known')
    args = parser.parse_args()
    questions = [TaskQuestion(q) for q in args.tasks] if args.tasks else None
    for dataset_id in (DTO_DATASETS if args.all else [args.dataset]):
        output = generate_from_export(
            args.source_root / dataset_id, path=args.output_dir / dataset_id / 'dataset.jsonl',
            task_questions=questions, repetitions=args.repetitions,
            supplier_revision=args.supplier_revision,
        )
        print(f'Generated {output}')


if __name__ == '__main__':
    main()
