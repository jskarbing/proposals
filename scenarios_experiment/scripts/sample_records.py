"""Display random response records matching column filters, without changing files."""
import pandas as pd
import argparse
import json


def sample_records(csv_path, filters, display_columns, n_samples):
    """Find and display random samples matching all filter criteria.

    Args:
        csv_path: Path to the CSV file.
        filters: Dict of {column_name: desired_value} to filter on.
        display_columns: Additional column names to display.
        n_samples: Number of random samples to show.
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
        raise ValueError('n_samples must be a positive integer')
    df = pd.read_csv(csv_path)
    missing = (set(filters) | set(display_columns)) - set(df.columns)
    if missing:
        raise ValueError(f'Requested columns not found: {sorted(missing)}')

    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        mask &= df[col] == val

    matches = df[mask]
    if matches.empty:
        print("No records match the specified filters.")
        return

    n = min(n_samples, len(matches))
    samples = matches.sample(n, random_state=None)

    cols_to_show = list(filters.keys()) + [c for c in display_columns if c not in filters]

    for i, (_, row) in enumerate(samples.iterrows()):
        print(f"\n--- Sample {i + 1}/{n} ---")
        for col in cols_to_show:
            print(f"  {col}: {row[col]}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path')
    parser.add_argument('--filters', default='{}', help='JSON object, e.g. {"metadata_theta_index": 1}')
    parser.add_argument('--columns', nargs='+', default=['id', 'llm', 'metadata_task_question'])
    parser.add_argument('-n', '--n-samples', type=int, default=3)
    args = parser.parse_args()
    filters = json.loads(args.filters)
    if not isinstance(filters, dict):
        parser.error('--filters must be a JSON object')
    sample_records(args.csv_path, filters, args.columns, args.n_samples)
