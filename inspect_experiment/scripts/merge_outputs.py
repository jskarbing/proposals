import pandas as pd
import sys

def merge_csvs(csv_path1, csv_path2, output_path):
    df1 = pd.read_csv(csv_path1)
    df2 = pd.read_csv(csv_path2)
    merged = pd.concat([df1, df2], ignore_index=True)
    merged.to_csv(output_path, index=False)

if __name__ == '__main__':
    merge_csvs(sys.argv[1], sys.argv[2], sys.argv[3])
