"""Prepare saved responses and report coverage without importing fitting code."""
from pathlib import Path

from .data_io import load_csv_data, prepare_data_for_analysis
from .check_invalid_responses import response_coverage, save_response_coverage


def prepare_results(csv_path, experiment_path):
    """Validate against saved input when available, then write prepared outputs."""
    report = response_coverage(csv_path, experiment_path)
    data = prepare_data_for_analysis(load_csv_data(csv_path), experiment_path)
    save_response_coverage(report, Path(experiment_path) / 'run_output_data')
    print(report.status.value_counts().to_string())
    if not report.attrs['coverage_checked']:
        print('Exact sample coverage unavailable without a saved dataset.')
    return data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path')
    parser.add_argument('experiment_path')
    args = parser.parse_args()
    prepare_results(args.csv_path, args.experiment_path)
