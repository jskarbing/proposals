import os
import json
import pandas as pd
from inspect_ai.log import list_eval_logs, EvalSample
from inspect_ai.analysis import samples_df, Column, SampleColumn, EvalColumn
from datetime import datetime

from inspect_ai.analysis._dataframe.samples.extract import sample_input_as_str
from inspect_ai.analysis._dataframe.extract import list_as_str, score_values

from ..constants import NON_REASONING_LLMS

''' Customise columns to include in dataframe '''

# These experiment models return summaries even when Inspect calls the text
# `reasoning`. Keep this list explicit.
# https://platform.claude.com/docs/en/build-with-claude/extended-thinking
# https://ai.google.dev/gemini-api/docs/thinking
# https://developers.openai.com/api/docs/guides/reasoning#reasoning-summaries
SUMMARY_MODEL_NAMES = {
    "gpt-6-astra", "gpt-5-4", "gpt-5-4-mini",
    "claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-7",
    "claude-fable-5-1", "gemini-3-flash-preview", "gemini-3-1-pro-preview",
}


def _reasoning_blocks(sample):
    if not sample.output.choices:
        return []
    content = sample.output.choices[0].message.content
    return [block for block in content if block.type == "reasoning"] if isinstance(content, list) else []


def _is_summary_model(sample):
    name = sample.output.model.rsplit("/", 1)[-1].lower().replace(".", "-")
    # Providers may return a dated checkpoint rather than the requested alias.
    return any(name == model or name.startswith(model + "-") for model in SUMMARY_MODEL_NAMES)


def get_reasoning_str(sample: EvalSample) -> str:
    """Readable reasoning only, excluding encrypted content and known summaries."""
    if _is_summary_model(sample):
        return ""
    return "\n\n".join(block.reasoning for block in _reasoning_blocks(sample)
                        if not block.redacted and block.reasoning)


def get_reasoning_summary(sample: EvalSample) -> str:
    """Join explicit summaries and readable thinking from known summary models."""
    texts = []
    for block in _reasoning_blocks(sample):
        if block.summary:
            texts.append(block.summary)
        elif not block.redacted and _is_summary_model(sample) and block.reasoning:
            texts.append(block.reasoning)
    return "\n\n".join(texts)


def get_reasoning_details_json(sample: EvalSample) -> str:
    """Preserve raw reasoning structures and Inspect blocks without flattening.

    Each call retains its event index, model, response ID, provider and original
    reasoning structures. Raw blocks keep unknown child fields, signatures and
    encrypted data. False raw_response_available distinguishes an unavailable
    payload from a response with no reasoning. Logs remain the complete record
    for replay, including prompts, answers and other response fields.
    """
    calls = []
    for index, event in enumerate(sample.events):
        if event.event != "model":
            continue
        response = event.call.response if event.call else None
        record = {"event_index": index, "model": event.model,
                  "raw_response_available": response is not None}
        if response is not None:
            record.update({"response_id": response.get("id"),
                           "returned_model": response.get("model"),
                           "provider": response.get("provider"),
                           "usage": response.get("usage")})
            if "choices" in response:
                record["format"] = "chat_completions"
                record["choices"] = [
                    {"index": choice.get("index"), "message": {
                        key: value for key, value in choice.get("message", {}).items()
                        if "reasoning" in key or "thinking" in key}}
                    for choice in response["choices"]
                ]
            elif "output" in response:
                record["format"] = "responses"
                record["reasoning"] = response.get("reasoning")
                record["output"] = [
                    {"index": i, "item": item}
                    for i, item in enumerate(response["output"])
                    if item.get("type") == "reasoning"
                ]
            elif "content" in response:
                record["format"] = "anthropic_messages"
                record["content"] = [
                    {"index": i, "item": item}
                    for i, item in enumerate(response["content"])
                    if item.get("type") in ("thinking", "redacted_thinking")
                ]
            else:
                record["format"] = "unknown"
        calls.append(record)
    return json.dumps({
        "model": sample.output.model,
        "inspect_blocks": [block.model_dump(mode="json") for block in _reasoning_blocks(sample)],
        "calls": calls,
    }, ensure_ascii=False)


def get_response_str(sample: EvalSample) -> str:
    """Extract the assistant's plain text response from a sample.

    Scans the first choice's message content and returns the `text` field
    from the first segment with type "text". Returns an empty string if no
    choices are present (e.g. a sample where the model produced no output
    at all) or if no text segment exists.

    Args:
        sample: The `EvalSample` containing the LLM output for an Inspect AI run.

    Returns:
        The assistant's text response, or an empty string if not present.
    """
    if not sample.output.choices:
        return ""
    message_content = sample.output.choices[0].message.content

    # For some non-reasoning LLMs, the message content is a string
    if isinstance(message_content, str):
        return message_content

    # For reasoning LLMs, message content is a list containing both LLM reasoning and LLM responses
    elif isinstance(message_content, list):
        for content in message_content:
            if content.type == "text":
                return content.text
    return ""

def expand_non_reasoning_cot(df, col='response'):
    """Expands the COT from the JSON string in the response column for non-reasoning LLMs.

    Args:
        df: DataFrame containing the column to expand.
        col: Name of the column to expand. Defaults to 'response'.

    Returns:
        DataFrame with the original column containing only the JSON string, and a new column for COT.
    """
 
    # Clean potential fences and inline backticks from response column, to avoid these ending up in the COT string.
    df[col] = df[col].str.strip("```json").str.strip("```").str.strip("\n")
    
    non_reasoning_mask = df['llm'].isin(NON_REASONING_LLMS)

    def separate_cot_from_json(x):
        start = x.find("{")
        end = x.find("}")
        cot_str = x[:start] + x[end+1:]
        json_str = x[start:end+1]
        return cot_str, json_str

    cots_json_strs = df[non_reasoning_mask][col].apply(separate_cot_from_json)
    df.loc[non_reasoning_mask, 'cot'] = cots_json_strs.apply(lambda x: x[0])
    df.loc[non_reasoning_mask, col] = cots_json_strs.apply(lambda x: x[1])

    return df

def expand_json_col(df, col='response'):
    """Expand JSON strings in a column into separate columns.
    
    Attempts to parse JSON strings in the specified column and expands nested
    JSON objects into separate columns. For rows where JSON parsing succeeds,
    the original column value is cleared. For rows where parsing fails or the
    value is not JSON, the original column value is preserved.
    
    Args:
        df: DataFrame containing the column to expand.
        col: Name of the column to expand. Defaults to 'response'.
    
    Returns:
        DataFrame with the original column (values cleared for successfully
        expanded rows) and new columns prefixed with '{col}.' containing the
        expanded JSON fields.
    
    Example:
        If the 'response' column contains '{"label": "Threat", "action": "accept"}',
        the returned DataFrame will have columns 'response.label' and 'response.action'
        with the original 'response' column cleared for that row.
    """

    # Clean potential fences and inline backticks from response column
    df[col] = df[col].str.strip("```json").str.strip("```").str.strip("\n")

    # attempt to parse each cell as JSON, falling back to None
    def parse_json_or_none(x):
        try:
            result = json.loads(x)
            return result if isinstance(result, dict) else None
        except (json.JSONDecodeError, ValueError, TypeError):
            return None

    parsed = df[col].apply(parse_json_or_none)

    # Only normalize rows that successfully parsed as dicts
    dict_mask = parsed.notna()
    if dict_mask.any():
        expanded = pd.json_normalize(parsed[dict_mask].tolist())
        expanded.index = df.index[dict_mask]
        expanded = expanded.reindex(df.index)
    else:
        expanded = pd.DataFrame(index=df.index)

    # Prefix expanded columns
    expanded.columns = [f"{col}.{c}" for c in expanded.columns]

    # Clear the original column for rows where JSON parsing succeeded
    df[col] = df[col].mask(dict_mask, None)

    return pd.concat([df, expanded], axis=1)

SampleReasoning: list[Column] = [
    SampleColumn("reasoning", path=get_reasoning_str, required=True, full=True),
    SampleColumn("reasoning_summary", path=get_reasoning_summary, required=True, full=True),
    SampleColumn("reasoning_details_json", path=get_reasoning_details_json, required=True, full=True)
]

SampleAssistantMessage: list[Column] = [
    SampleColumn("response", path=get_response_str, required=True, full=True)
]

def get_metadata_json(sample: EvalSample) -> str:
    """Preserve full sample metadata values and types alongside flat columns."""
    return json.dumps(sample.metadata, ensure_ascii=False)


CustomColumns: list[Column] = [
    SampleColumn("metadata_*", path="metadata", full=True),
    SampleColumn("metadata_json", path=get_metadata_json, full=True, required=True),
    SampleColumn("id", path="id", required=True, type=str),
    EvalColumn("llm", path="eval.model"),
    EvalColumn("metadata", path="eval.metadata"),
    SampleColumn("input", path=sample_input_as_str, required=True, full=True),
    SampleColumn("target", path="target", required=True, value=list_as_str, full=True),
    SampleColumn("score_*", path="scores", value=score_values),
]

def export_csv_from_logs(log_paths, experiment_path):

    """Create a CSV of evaluation samples from one or more Inspect logs.

    Args:
        log_paths: Log file paths whose samples should populate the CSV.
        experiment_path: Experiment directory containing run_output_data.

    Returns:
        str: Path to the generated CSV in the experiment's run_output_data.
    """

    # Create dataframe from logs.
    df = samples_df(logs=log_paths, columns= CustomColumns + SampleAssistantMessage + SampleReasoning)

    # If df contains responses from non-reasoning LLMs, separate out the COT for these records. 
    if any(df['llm'].isin(NON_REASONING_LLMS)):
        df = expand_non_reasoning_cot(df, 'response')
    
    # Then expand the JSON for all records, and clear the response column for records where JSON parsing succeeded.
    df = expand_json_col(df, 'response')


    os.makedirs(f"{experiment_path}/run_output_data/", exist_ok=True)
    csv_path = f"{experiment_path}/run_output_data/{datetime.now().strftime("%y%m%d_%H-%M-%S")}_inspect-ai_outputs.csv"
    df[df.columns].to_csv(csv_path, index=False)

    return csv_path

if __name__ == '__main__':

    export_csv_from_logs()
