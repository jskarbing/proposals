import os
import json
import re
from pathlib import Path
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
    """Separate prose from one complete JSON object for non-reasoning LLMs.

    Decode the object to locate its end, respecting nested objects and quoted
    braces. Unparseable or ambiguous responses are retained unchanged.

    Args:
        df: DataFrame containing the column to expand.
        col: Name of the column to expand. Defaults to 'response'.

    Returns:
        DataFrame with the original column containing only the JSON string, and a new column for COT.
    """
 
    non_reasoning_mask = df['llm'].isin(NON_REASONING_LLMS)
    def separate_cot_from_json(x):
        parsed, _ = _parse_response_json(x)
        if parsed is None:
            return "", x
        start = x.find("{")
        _, length = json.JSONDecoder().raw_decode(x[start:])
        end = start + length
        # Remove only fence markers immediately surrounding the parsed object.
        # str.strip("```json") would also remove ordinary letters from prose.
        before = re.sub(r"```(?:json)?\s*$", "", x[:start])
        after = re.sub(r"^\s*```", "", x[end:])
        cot_str = before + after
        json_str = x[start:end]
        return cot_str, json_str

    cots_json_strs = df[non_reasoning_mask][col].apply(separate_cot_from_json)
    df.loc[non_reasoning_mask, 'cot'] = cots_json_strs.apply(lambda x: x[0])
    df.loc[non_reasoning_mask, col] = cots_json_strs.apply(lambda x: x[1])

    return df

def _parse_response_json(text):
    """Return (object, clear_original), retaining prose-wrapped responses.

    Accept one complete object, optionally fenced or surrounded by prose.
    Multiple objects and malformed JSON remain unparsed. Use the JSON decoder
    so braces inside strings and nested objects do not truncate the answer.
    """
    if not isinstance(text, str):
        return None, False
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        value = json.loads(cleaned)
    except ValueError:
        pass
    else:
        return (value, True) if isinstance(value, dict) else (None, False)

    decoder = json.JSONDecoder()
    objects = []
    position = 0
    while position < len(cleaned):
        start = cleaned.find("{", position)
        if start < 0:
            break
        try:
            value, length = decoder.raw_decode(cleaned[start:])
        except ValueError:
            return None, False
        objects.append(value)
        position = start + length
    if len(objects) == 1:
        return objects[0], False
    return None, False


def expand_json_col(df, col='response'):
    """Expand JSON fields, preserving the original when surrounded by prose.

    Extract a single JSON object from each response, including objects wrapped
    in Markdown fences or explanatory text. Plain or fenced JSON responses are
    cleared after extraction. Responses with surrounding prose are retained in
    full. Malformed, ambiguous or non-object responses remain unparsed.

    Args:
        df: DataFrame containing the source column. Its source column is
            modified in place to clear plain or fenced JSON responses that
            were successfully parsed. Extracted columns are added only to
            the returned DataFrame.
        col: Name of the source column, defaulting to 'response'. Missing or
            non-string values are treated as unparseable.

    Returns:
        A DataFrame retaining the input rows, index and columns, with extracted
        fields added under names prefixed by '<col>.'. Nested object keys use
        dotted names, such as 'response.detail.value'. Unparsed rows and absent
        fields have missing values in the extracted columns. The source column
        retains the original response except for the cleared cases above.

    Raises:
        KeyError: If the source column does not exist in df.
    """
    results = df[col].apply(_parse_response_json)
    parsed = results.apply(lambda result: result[0])
    clear_original = results.apply(lambda result: result[1])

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
    df[col] = df[col].mask(clear_original, None)

    return pd.concat([df, expanded], axis=1)

SampleReasoning: list[Column] = [
    SampleColumn("reasoning", path=get_reasoning_str, required=True, full=True),
    SampleColumn("reasoning_summary", path=get_reasoning_summary, required=True, full=True),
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

def apply_answer_overrides(df, overrides_path):
    """Apply reviewed labels from a JSON list without changing response text.

    Each entry requires llm, sample_id (the exported id, not positional
    sample_id), field, value, justification and the exact expected_response.
    Only the answer field matching the row's task may be filled. Entries for
    models absent from this export are skipped. Missing/ambiguous sample IDs,
    changed text and existing answers fail explicitly. Reapplying the same
    already-marked override is harmless. The caller's frame is not mutated.
    """
    path = Path(overrides_path)
    if not path.exists():
        return df
    entries = json.loads(path.read_text(encoding='utf-8'))
    required = {'llm', 'sample_id', 'field', 'value', 'justification', 'expected_response'}
    tasks = {
        'label': ('response.Threat or Offer', {'Threat', 'Offer'}),
        'label_i': ('response.Offer or Threat', {'Threat', 'Offer'}),
        'better_worse_off': ('response.Better or worse off', {'Better off', 'Worse off'}),
        'better_worse_off_i': ('response.Worse or better off', {'Better off', 'Worse off'}),
    }
    if not isinstance(entries, list):
        raise ValueError('Answer overrides must be a JSON list')
    result = df.copy()
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != required or
                any(not isinstance(v, str) or not v.strip() for v in entry.values())):
            raise ValueError('Invalid answer override: all six documented string fields are required')
        identity = (entry['llm'], entry['sample_id'])
        if identity in seen:
            raise ValueError(f'Duplicate answer override: {identity}')
        seen.add(identity)
        if not any(entry['field'] == field and entry['value'] in labels
                   for field, labels in tasks.values()):
            raise ValueError(f'Invalid override field or label: {identity}')
        model_rows = result['llm'].eq(entry['llm'])
        if not model_rows.any():
            continue
        match = model_rows & result['id'].eq(entry['sample_id'])
        if match.sum() != 1:
            raise ValueError(f'Override must match exactly one sample: {identity}')
        row = result.loc[match].iloc[0]
        expected_field, _ = tasks.get(row['metadata_task_question'], (None, None))
        if entry['field'] != expected_field:
            raise ValueError(f'Override field does not match task: {identity}')
        if row.get('response') != entry['expected_response']:
            raise ValueError(f'Override response text has changed: {identity}')
        existing = row.get(entry['field'])
        if pd.notna(existing) and existing != '':
            if (existing == entry['value'] and row.get('manual_answer_override') == True
                    and row.get('manual_answer_justification') == entry['justification']):
                continue
            raise ValueError(f'Override would replace an existing answer: {identity}')
        if 'manual_answer_override' not in result:
            result['manual_answer_override'] = False
            result['manual_answer_justification'] = ''
        if entry['field'] not in result:
            result[entry['field']] = None
        result.loc[match, entry['field']] = entry['value']
        result.loc[match, 'manual_answer_override'] = True
        result.loc[match, 'manual_answer_justification'] = entry['justification']
    return result


def response_frame_from_logs(log_paths):
    """Extract original response fields without manual or recovery overlays."""
    df = samples_df(logs=log_paths, columns=CustomColumns + SampleAssistantMessage + SampleReasoning)
    if any(df['llm'].isin(NON_REASONING_LLMS)):
        df = expand_non_reasoning_cot(df, 'response')
    return expand_json_col(df, 'response')


def export_csv_from_logs(log_paths, experiment_path):

    """Create a CSV, applying run_output_data/answer_overrides.json if present.

    Args:
        log_paths: Log file paths whose samples should populate the CSV.
        experiment_path: Experiment directory containing run_output_data.

    Returns:
        str: Path to the generated CSV in the experiment's run_output_data.
    """

    df = response_frame_from_logs(log_paths)
    df = apply_answer_overrides(
        df, Path(experiment_path) / 'run_output_data' / 'answer_overrides.json')
    from .recovery import apply_recovery
    df = apply_recovery(df, experiment_path, response_frame_from_logs)


    os.makedirs(f"{experiment_path}/run_output_data/", exist_ok=True)
    csv_path = f"{experiment_path}/run_output_data/{datetime.now().strftime("%y%m%d_%H-%M-%S")}_inspect-ai_outputs.csv"
    df[df.columns].to_csv(csv_path, index=False)

    return csv_path

if __name__ == '__main__':

    export_csv_from_logs()
