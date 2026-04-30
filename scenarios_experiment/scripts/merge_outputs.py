import pandas as pd
import sys
from typing import List

def merge_csvs(csv_paths: List[str], output_path: str):
    dataframes = [pd.read_csv(path) for path in csv_paths]
    merged = pd.concat(dataframes, ignore_index=True)
    merged.to_csv(output_path, index=False)

if __name__ == '__main__':
    # Usage: python merge_outputs.py <output_path> <csv_path1> <csv_path2> [csv_path3 ...]
    output_path = sys.argv[1]
    csv_paths = sys.argv[2:]
    merge_csvs(csv_paths, output_path)
