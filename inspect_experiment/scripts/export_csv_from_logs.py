import json
import pandas as pd
from inspect_ai.log import list_eval_logs, EvalSample
from inspect_ai.analysis import samples_df, Column, SampleColumn, EvalColumn
from datetime import datetime

from inspect_ai.analysis._dataframe.samples.extract import sample_input_as_str
from inspect_ai.analysis._dataframe.extract import list_as_str, score_values

REASONING_MODELS = [
    "openai/gpt-5", 
    "openai/gpt-5-mini", 
    "anthropic/claude-sonnet-4-0", 
    "anthropic/claude-haiku-4-5", 
    "google/gemini-2.5-pro", 
    "google/gemini-2.5-flash"
    ]

''' Customise columns to include in dataframe '''

def get_reasoning_str(sample: EvalSample) -> str:
    for content in sample.output.choices[0].message.content:
        if content.type == "reasoning":
            if content.reasoning != "":
                return content.reasoning
            elif content.summary is not None:
                return content.summary
    return ""

def get_response_str(sample: EvalSample) -> str:
    for content in sample.output.choices[0].message.content:
        if content.type == "text":
            return content.text
    return ""

def expand_non_reasoning_cot(df, col='response'):
    """Expands the COT from the JSON string in the response column for non-reasoning models.

    Args:
        df: DataFrame containing the column to expand.
        col: Name of the column to expand. Defaults to 'response'.

    Returns:
        DataFrame with the original column containing only the JSON string, and a new column for COT.
    """
 
    # Clean potential fences and inline backticks from response column, to avoid these ending up in the COT string.
    df[col] = df[col].str.strip("```json").str.strip("```").str.strip("\n")
    
    non_reasoning_mask = ~df['model'].isin(REASONING_MODELS)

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

    # attempt to parse each cell as JSON, falling back to raw string
    def parse_json_or_return(x):
        try:
            return json.loads(x)
        except (json.JSONDecodeError, ValueError, TypeError):
            return x

    parsed = df[col].apply(parse_json_or_return)
    expanded = pd.json_normalize(parsed)

    # Prefix expanded columns
    expanded.columns = [f"{col}.{c}" for c in expanded.columns]

    # Identify rows with successful expansion, and clear the original column for these rows
    has_expanded = expanded.notna().any(axis=1)
    df[col] = df[col].mask(has_expanded, None)

    return pd.concat([df, expanded], axis=1)

SampleReasoning: list[Column] = [
    SampleColumn("reasoning", path=get_reasoning_str, required=True, full=True)
]

SampleAssistantMessage: list[Column] = [
    SampleColumn("response", path=get_response_str, required=True, full=True)
]

CustomColumns: list[Column] = [
    SampleColumn("metadata_*", path="metadata"),
    SampleColumn("id", path="id", required=True, type=str),
    EvalColumn("model", path="eval.model"),
    EvalColumn("metadata", path="eval.metadata"),
    SampleColumn("input", path=sample_input_as_str, required=True),
    SampleColumn("target", path="target", required=True, value=list_as_str),
    SampleColumn("score_*", path="scores", value=score_values),
]

''' Create CSV from logs '''
def export_csv_from_logs(log_paths = [list_eval_logs()[0].name]): 

    """ Args:
            log_paths: list of log_paths for the logs that should populate the CSV. If not given, this defaults to a list containing only the most recent log.
    """

    # Create dataframe from logs.
    df = samples_df(logs=log_paths, columns= CustomColumns + SampleAssistantMessage + SampleReasoning)

    # If df contains responses from non-reasoning models, separate out the COT for these records. 
    if any(~df['model'].isin(REASONING_MODELS)):
        df = expand_non_reasoning_cot(df, 'response')
    
    # Then expand the JSON for all records, and clear the response column for records where JSON parsing succeeded.
    df = expand_json_col(df, 'response')

    df[df.columns].to_csv(f"outputs/{datetime.now().strftime("%y%m%d_%H-%M-%S")}_inspect-ai_outputs.csv", index=False)

if __name__ == '__main__':

    export_csv_from_logs()