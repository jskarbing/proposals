from dotenv import load_dotenv

# Load API keys from .env before importing/instantiating any provider clients.
# Inspect AI loads .env inside its eval() entrypoint, but ``get_model()`` is
# called eagerly here (in ``_build_models_with_configs``) and would fail with
# a missing-key error if the env weren't already populated.
load_dotenv()

from inspect_ai import eval, eval_retry
from inspect_ai.log import list_eval_logs
from inspect_ai.model import GenerateConfig, get_model

from .scripts.export_csv_from_logs import export_csv_from_logs
from .analysis.analysis import analyse_csv
from .task import distinguish_threats_and_offers
from .constants import NON_REASONING_LLMS


# Claude 4.6+ models use adaptive thinking by default. Setting
# ``reasoning_tokens`` causes Inspect AI's Anthropic provider to also emit
# ``thinking: {type: "enabled", budget_tokens: N}`` in the request, which on
# Sonnet 4.6 / Opus 4.6 is deprecated and on Opus 4.7 is no longer
# supported (the API rejects manual thinking). Suppress ``reasoning_tokens``
# for these models so they get pure adaptive thinking + effort.
_CLAUDE_46_PLUS_FRAGMENTS = (
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-mythos",
)


def _is_claude_46_plus(name: str) -> bool:
    name = name.lower()
    return any(frag in name for frag in _CLAUDE_46_PLUS_FRAGMENTS)


def _build_models_with_configs(llm_names, reasoning_args):
    """Pre-configure each LLM with its own ``GenerateConfig``.

    Models are built upfront via ``get_model(..., config=...)`` so each one
    carries its own provider-specific reasoning config through to its
    provider. Models in ``NON_REASONING_LLMS`` skip the reasoning config
    entirely so providers don't reject unsupported parameters.

    For Claude 4.6+ (Sonnet 4.6, Opus 4.6/4.7), ``reasoning_tokens`` is
    set to None and replaced with ``thinking={"type": "adaptive"}`` via
    ``extra_body``.

    For older Claude 4.x (Haiku 4.5, Sonnet 4.5), ``reasoning_tokens`` is
    kept because manual thinking with ``budget_tokens`` is their proper mode.
    """
    models = []
    for name in llm_names:
        if name in NON_REASONING_LLMS:
            models.append(get_model(name))
            continue
        is_46_plus = _is_claude_46_plus(name)
        tokens = None if is_46_plus else reasoning_args["tokens"]
        extra_body = {"thinking": {"type": "adaptive"}} if is_46_plus else None
        cfg = GenerateConfig(
            reasoning_effort=reasoning_args["effort"],
            reasoning_summary=reasoning_args["summary"],
            reasoning_tokens=tokens,
            extra_body=extra_body,
        )
        models.append(get_model(name, config=cfg))
    return models


def main(tasks, llms, reasoning_args, experiment_path):
    """Run the end-to-end evaluation, logging, CSV export and analysis.

    Args:
        tasks: Sequence of ``inspect_ai.Task`` instances to evaluate.
        llms: List of LLM identifier strings (e.g. ``"anthropic/claude-sonnet-4-6"``).
        reasoning_args: Dictionary of reasoning configuration applied to each
            reasoning model: ``effort``, ``summary``, ``tokens``.
        experiment_path: Directory path where evaluation logs, output
            CSVs and analysis output should be written.

    Returns:
        None
    """

    log_dir = f"{experiment_path}/run_logs"

    # Pre-configure each LLM with the appropriate per-model reasoning config.
    # Building ``Model`` objects upfront lets us emit provider-specific
    # request shapes (e.g. ``thinking: {type: "adaptive"}`` for Claude 4.6+)
    # that Inspect AI's eval-level reasoning kwargs can't express.
    models = _build_models_with_configs(llms, reasoning_args)

    logs = eval(
        tasks,
        model=models,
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