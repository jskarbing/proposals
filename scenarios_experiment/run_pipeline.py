from dotenv import load_dotenv
from inspect import signature

# Load API keys from .env before importing/instantiating any provider clients.
# Inspect AI loads .env inside its eval() entrypoint, but ``get_model()`` is
# called eagerly here (in ``_build_models_with_configs``) and would fail with
# a missing-key error if the env weren't already populated.
load_dotenv()

from inspect_ai import eval, eval_retry
from inspect_ai.model import GenerateConfig, get_model

from .scripts.export_csv_from_logs import export_csv_from_logs
from .scripts.experiment_inputs import resolve_dataset_path, preserve_experiment_input
from .task import distinguish_threats_and_offers
from .constants import NON_REASONING_LLMS, DEFAULT_LLMS


# Models that only accept a reasoning *token budget* rather than an effort
# level (Claude 4.5 and earlier, Gemini 2.5). Matched as substrings of the
# normalised model name so both the direct-provider and OpenRouter ids match.
#
# Through OpenRouter, sending ``reasoning_effort`` to these models makes
# OpenRouter derive a budget as a percentage of an undocumented default
# ``max_tokens``. Sending an explicit ``reasoning_tokens`` instead is
# forwarded verbatim as ``budget_tokens`` (Anthropic) / ``thinkingBudget``
# (Google). ``max_tokens`` must then be set as well because Anthropic requires
# the budget to be strictly below it.
BUDGET_BASED_REASONING_LLM_FRAGMENTS = (
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "gemini-2-5-pro",
    "gemini-2-5-flash",
)

# Mirrors the fixed table Inspect AI uses to bridge ``reasoning_effort`` to a
# token budget on budget-only models, so that a budget-based model gets the
# same budget it would receive from Inspect on its direct provider route.
EFFORT_TO_REASONING_BUDGET = {
    "minimal": 2048,
    "low": 4096,
    "medium": 10000,
    "high": 16000,
    "xhigh": 32000,
    "max": 32000,
}

# Mirrors Inspect AI's Anthropic default: 32000 base plus the reasoning
# budget. Anthropic requires the budget to be strictly below ``max_tokens``.
BASE_MAX_TOKENS_FOR_BUDGET_BASED_LLMS = 32000

# Responses forwards reasoning_summary for Astra through OpenRouter.
RESPONSES_API_LLMS = {"openrouter/openai/gpt-6-astra"}

# OpenRouter routing applied to every OpenRouter model. By default OpenRouter
# silently drops parameters a host doesn't support (e.g. the reasoning
# settings) and may route to hosts that store or train on prompts.
OPENROUTER_PROVIDER_DEFAULTS = {"require_parameters": True, "data_collection": "deny"}


def _raw_api_logging_options(evaluate):
    """Keep every raw call on newer Inspect versions.

    Inspect 0.3.137 saves raw calls automatically and its eval_retry does not
    accept log_model_api. Newer releases expose the option and may otherwise
    save only a subset of calls.
    """
    return {"log_model_api": True} if "log_model_api" in signature(evaluate).parameters else {}


def _normalised_model_name(name: str) -> str:
    """Lowercase and replace dots with dashes so that e.g. the OpenRouter id
    ``anthropic/claude-haiku-4.5`` and the Anthropic id ``claude-haiku-4-5``
    compare equal."""
    return name.lower().replace(".", "-")


def _is_budget_based_reasoning_llm(name: str) -> bool:
    normalised_name = _normalised_model_name(name)
    return any(fragment in normalised_name for fragment in BUDGET_BASED_REASONING_LLM_FRAGMENTS)


def _openrouter_provider_args(name):
    """Return the ``provider`` model arg for an OpenRouter model, else ``{}``.

    Responses API models get nothing: Inspect 0.3.137's Responses path does
    not forward the ``provider`` model arg.
    """
    if not name.startswith("openrouter/") or name in RESPONSES_API_LLMS:
        return {}
    return {"provider": dict(OPENROUTER_PROVIDER_DEFAULTS)}


def _build_models_with_configs(llm_names, reasoning_args):
    """Pre-configure each LLM with its own ``GenerateConfig``.

    Models are built upfront via ``get_model(..., config=...)`` so each one
    carries its own reasoning config through to its provider.

    * Models in ``NON_REASONING_LLMS`` get no reasoning config at all, so
      providers don't reject unsupported parameters.
    * Budget-based models (see ``BUDGET_BASED_REASONING_LLM_FRAGMENTS``) get
      an explicit ``reasoning_tokens`` budget equivalent to the requested
      effort level, plus a matching ``max_tokens``. (``reasoning_effort`` is
      deliberately NOT set for them, since Inspect AI's OpenRouter provider 
      sends only the effort whenever both are present.)
    * All other reasoning models get ``reasoning_effort`` only. Inspect AI
      maps this natively per provider (OpenAI effort, Claude 4.6+ adaptive
      thinking, Gemini 3+ thinking level), and OpenRouter passes it through
      for models that expose a native effort level.
    * OpenRouter models also get the routing from ``_openrouter_provider_args``.
    """
    normalised_non_reasoning_llms = {_normalised_model_name(name) for name in NON_REASONING_LLMS}
    models = []
    for name in llm_names:
        provider_args = _openrouter_provider_args(name)
        if _normalised_model_name(name) in normalised_non_reasoning_llms:
            models.append(get_model(name, **provider_args))
            continue
        if _is_budget_based_reasoning_llm(name):
            reasoning_budget = EFFORT_TO_REASONING_BUDGET[reasoning_args["effort"]]
            cfg = GenerateConfig(
                reasoning_tokens=reasoning_budget,
                max_tokens=BASE_MAX_TOKENS_FOR_BUDGET_BASED_LLMS + reasoning_budget,
            )
        else:
            cfg = GenerateConfig(
                reasoning_effort=reasoning_args["effort"],
                reasoning_summary=reasoning_args["summary"],
            )
        model_args = (
            {"responses_api": True, "responses_store": False}
            if name in RESPONSES_API_LLMS else {}
        )
        models.append(get_model(name, config=cfg, **model_args, **provider_args))
    return models


def main(dataset_name, llms, reasoning_args, experiment_path, *, dataset_path=None,
         generation_settings=None, reuse_existing_input=False,
         prepare=True, fit_models=False):
    """Evaluate and export responses, optionally prepare results and fit models.

    Args:
        dataset_name: Dataset name, or None when dataset_path is supplied.
        dataset_path: Optional explicit source JSONL path.
        generation_settings: Known generation settings, or None when unknown.
        prepare: Write prepared data and response coverage reports (default True).
        fit_models: Explicitly invoke existing statistical analysis after preparation.
            Requires prepare=True. Existing formulas are used unchanged.
        reuse_existing_input: Verify and reuse an existing matching snapshot.
        llms: List of LLM identifier strings (e.g. ``"anthropic/claude-sonnet-4-6"``).
        reasoning_args: Dictionary of reasoning configuration applied to each
            reasoning model: ``effort`` and ``summary`` (OpenAI only).
        experiment_path: Directory path where evaluation logs, output
            CSVs and analysis output should be written.

    Returns:
        Path to the exported response CSV.
    """

    if fit_models and not prepare:
        raise ValueError('fit_models=True requires prepare=True')
    stages = {'evaluate': True, 'export': True, 'prepare': prepare, 'fit_models': fit_models}
    evaluation_settings = {
        "fail_on_error": 2, "continue_on_fail": False, "max_retries": 2,
        "max_connections": 200,
        **_raw_api_logging_options(eval),
    }
    source = resolve_dataset_path(dataset_name, dataset_path)
    snapshot = preserve_experiment_input(
        source, experiment_path, models=llms, reasoning_args=reasoning_args,
        evaluation_settings=evaluation_settings, generation_settings=generation_settings,
        reuse_existing=reuse_existing_input, stages=stages,
    )
    tasks = [distinguish_threats_and_offers(dataset_path=str(snapshot))]

    log_dir = f"{experiment_path}/run_logs"

    # Pre-configure each LLM with the appropriate per-model reasoning config.
    # Building ``Model`` objects upfront lets us give budget-based models an
    # explicit token budget while effort-based models get an effort level,
    # which Inspect AI's eval-level reasoning kwargs can't express per model.
    models = _build_models_with_configs(llms, reasoning_args)

    logs = eval(
        tasks,
        model=models,
        log_dir=log_dir,
        **evaluation_settings,
    )

    for i, log in enumerate(logs):
        if log.status != "success":
            logs[i] = eval_retry(
                log, log_dir=log_dir, **_raw_api_logging_options(eval_retry)
            )[0]
            if logs[i].status != "success":
                raise RuntimeError(
                    f"Evaluation failed after retry."
                    f"Status: {logs[i].status}, Model: {logs[i].eval.model},"
                    f"Log: {logs[i].location}"
                )

    log_paths = [log.location for log in logs]
    print(f"Created log paths: {log_paths}. Combining the responses from these into one CSV file.")
    csv_path = export_csv_from_logs(log_paths, experiment_path)
    print(f'Finished creating CSV file at {csv_path}.')

    if prepare:
        from .analysis.prepare_results import prepare_results
        prepare_results(csv_path, experiment_path)
    if fit_models:
        from .analysis.analysis import analyse_csv
        analyse_csv(csv_path, save_path=experiment_path, fit_models=True)
    return csv_path


if __name__ == "__main__":
    # Replace this placeholder with the output directory for your experiment before running.
    experiment_path = "scenarios_experiment/experiments/new_experiment"

    dataset_name = 'dto1_scripted_full_binding'
    reasoning_args = {
        "effort": "medium",
        "summary": "auto",
    }

    llms = DEFAULT_LLMS

    main(dataset_name, llms, reasoning_args, experiment_path)
