from inspect_ai import eval, eval_retry
from inspect_ai.log import list_eval_logs

from .scripts.export_csv_from_logs import export_csv_from_logs
from .analysis.analysis import analyse_csv
from .task import distinguish_threats_and_offers


def main(tasks, llms, reasoning_args, experiment_path):
    """Run the end-to-end evaluation, logging, CSV export and analysis.

    Args:
        tasks: Sequence of ``inspect_ai.Task`` instances to evaluate.
        llm: List of LLM identifiers to run for each task.
        reasoning_args: Dictionary of reasoning configuration passed to
            ``inspect_ai.eval`` (``effort``, ``summary``, ``tokens``).
        experiment_path: Directory path where evaluation logs, output 
            CSVs and analysis output should be written.

    Returns:
        None
    """

    log_dir = f"{experiment_path}/run_logs"

    logs = eval(
        tasks,
        model=llms,
        reasoning_effort = reasoning_args["effort"],
        reasoning_summary = reasoning_args["summary"],
        reasoning_tokens = reasoning_args["tokens"],
        log_dir=log_dir,
        fail_on_error = 2,
        continue_on_fail = False,
        max_retries=2,
    )

    for i, log in enumerate(logs):
        if log.status != "success":
            logs[i] = eval_retry(log)[0]
            if logs[i].status != "success":
                raise RuntimeError(
                    f"Evaluation failed after retry."
                    f"Status: {logs[i].status}, Model: {logs[i].eval.model},"
                    f"Log: {logs[i].location}"
                )  
    # Collect all log paths that were just created
    log_paths = [list_eval_logs(log_dir=log_dir)[i].name for i in range(len(llms))]
    print(f"Created log paths: {log_paths}. Combining the responses from these into one CSV file.")
    csv_path = export_csv_from_logs(log_paths, experiment_path)
    print(f'Finished creating CSV file at {csv_path}.')

    # Analyse the CSV file
    analyse_csv(csv_path, save_path = experiment_path)


if __name__ == "__main__":
    experiment_path = "scenarios_experiment/experiments/4_minimal_20260408"

    dataset_name = 'minimal'
    tasks = [distinguish_threats_and_offers(dataset_name)]
    reasoning_args = {
        "effort": "medium",
        "summary": "auto",
        "tokens": 4096,
    }

    llms = [
        "openai/gpt-5.4", 
        "openai/gpt-5.4-mini", 
        "openai/gpt-4o",
        # "openai/gpt-4o-mini",
        "anthropic/claude-sonnet-4-6", 
        "anthropic/claude-haiku-4-5",
        "openrouter/anthropic/claude-3.5-haiku",
        # "openrouter/anthropic/claude-3.5-sonnet",
        "openrouter/google/gemini-3.1-pro-preview",
        "openrouter/google/gemini-3-flash-preview",
        # "openrouter/google/gemini-2.5-pro",
        # "openrouter/google/gemini-2.5-flash",
        ]

    main(tasks, llms, reasoning_args, experiment_path)