"""Locations for supplied bodies, generated tasks and historical datasets."""
from pathlib import Path

DATASET_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = DATASET_ROOT / 'sources'
GENERATED_ROOT = DATASET_ROOT / 'generated'


def generated_dataset_path(dataset_name):
    """Return the task file within a named generated dataset directory."""
    if not dataset_name or Path(dataset_name).name != dataset_name or dataset_name in {'.', '..'}:
        raise ValueError('Dataset name must be a simple directory name')
    return GENERATED_ROOT / dataset_name / 'dataset.jsonl'
