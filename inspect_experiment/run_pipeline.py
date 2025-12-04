from inspect_ai import eval
from inspect_ai.log import list_eval_logs

from scripts.export_csv_from_logs import export_csv_from_logs
from scripts.analyse_output import analyse_csv
from task import distinguish_threats_and_offers


def main(tasks, models, reasoning_args, log_dir):
    """Run the end-to-end evaluation, logging, CSV export and analysis.

    Args:
        tasks: Sequence of ``inspect_ai.Task`` instances to evaluate.
        models: List of model identifiers to run for each task.
        reasoning_args: Dictionary of reasoning configuration passed to
            ``inspect_ai.eval`` (``effort``, ``summary``, ``tokens``).
        log_dir: Directory path where evaluation logs should be written.

    Returns:
        None
    """

    results = eval(
        tasks,
        model=models,
        reasoning_effort = reasoning_args["effort"],
        reasoning_summary = reasoning_args["summary"],
        reasoning_tokens = reasoning_args["tokens"],
        log_dir=log_dir,
    )

    # Collect all log paths that were just created
    log_paths = [list_eval_logs()[i].name for i in range(len(models))]
    print(f"Created log paths: {log_paths}. Combining the responses from these into one CSV file.")
    csv_path = export_csv_from_logs(log_paths)
    print(f'Finished creating CSV file at {csv_path}.')

    # Analyse the CSV file
    analyse_csv(csv_path)


if __name__ == "__main__":
    dataset_name = '1_5st_dataset_smaller_w_repetition'
    tasks = [distinguish_threats_and_offers(dataset_name)]
    reasoning_args = {
        "effort": "high",
        "summary": "detailed",
        "tokens": 4096,
    }
    log_dir = "./logs"

    models = [
        # "openai/gpt-5", 
        "openai/gpt-5-mini", 
        # "openai/gpt-4o",
        # "openai/gpt-4o-mini",
        # "anthropic/claude-sonnet-4-5", 
        # "anthropic/claude-haiku-4-5",
        "anthropic/claude-3-5-haiku-20241022",
        # "google/gemini-3-pro-preview"
        # "google/gemini-2.5-pro",
        "google/gemini-2.5-flash"
        ]

    main(tasks, models, reasoning_args, log_dir)