from inspect_ai import eval
from inspect_ai.log import list_eval_logs

from scripts.export_csv_from_logs import export_csv_from_logs
from task import distinguish_threats_and_offers


def main(tasks, models, reasoning_effort, reasoning_summary, log_dir):

    results = eval(
        tasks,
        model=models,
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        log_dir=log_dir,
    )

    # Collect all log paths that were just created
    log_paths = [list_eval_logs()[i].name for i in range(len(models))]
    print(f"Created log paths: {log_paths}. Combining the responses from these into one CSV file.")
    export_csv_from_logs(log_paths)
    print('Finished creating CSV file.')

    # Analyse the CSV file
    # TODO: Not yet implemented.


if __name__ == "__main__":
    tasks = [distinguish_threats_and_offers()]
    reasoning_effort = "high"
    reasoning_summary = "detailed"
    log_dir = "./logs"

    models = [
        # "openai/gpt-5", 
        "openai/gpt-5-mini", 
        # "anthropic/claude-sonnet-4-0", 
        # "anthropic/claude-haiku-4-5", 
        "anthropic/claude-3-5-haiku-20241022",
        # "google/gemini-2.5-pro",
        "google/gemini-2.5-flash"
        ]

    main(tasks, models, reasoning_effort, reasoning_summary, log_dir)