import json
import pandas as pd
from inspect_ai.log import list_eval_logs, EvalSample
from inspect_ai.analysis import samples_df, Column, SampleColumn, EvalColumn
from datetime import datetime

from inspect_ai.analysis._dataframe.samples.extract import sample_input_as_str
from inspect_ai.analysis._dataframe.extract import list_as_str, score_values


''' Customise columns to include in dataframe '''

def get_sample_reasoning_str(sample: EvalSample) -> str:
    for content in sample.output.choices[0].message.content:
        if content.type == "reasoning":
            return content.reasoning
    return ""

def get_assistant_message_str(sample: EvalSample) -> str:
    for content in sample.output.choices[0].message.content:
        if content.type == "text":
            return content.text
    return ""

def expand_json_col(df, col='assistant_message'):
    # attempt to parse each cell as JSON, falling back to raw string
    parsed = df[col].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
    expanded = pd.json_normalize(parsed)
    # prefix expanded columns
    expanded.columns = [f"{col}.{c}" for c in expanded.columns]
    return pd.concat([df.drop(columns=[col]), expanded], axis=1)

SampleReasoning: list[Column] = [
    SampleColumn("reasoning", path=get_sample_reasoning_str, required=True, full=True)
]

SampleAssistantMessage: list[Column] = [
    SampleColumn("assistant_message", path=get_assistant_message_str, required=True, full=True)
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

    # Create dataframe
    df = samples_df(logs=log_paths, columns= CustomColumns + SampleAssistantMessage + SampleReasoning)

    # if the model output is a JSON string in column 'assistant_message', expand it:
    if 'assistant_message' in df.columns and df['assistant_message'][0].startswith('{'):
        df = expand_json_col(df, 'assistant_message')

    df[df.columns].to_csv(f"outputs/{datetime.now().strftime("%y%m%d_%H-%M-%S")}_inspect-ai_outputs.csv", index=False)

if __name__ == '__main__':
    export_csv_from_logs()
